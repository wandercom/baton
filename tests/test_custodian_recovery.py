"""Offline recovery checks through the TCP adapter and lifecycle manager."""

from __future__ import annotations

import asyncio
import random
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from baton.adapter import Adapter
from baton.collapse import compute_mock_backends
from baton.custodian import Custodian
from baton.lifecycle import LifecycleManager
from baton.schemas import CircuitSpec, CircuitState, CustodianAction, NodeSpec, NodeStatus
from baton.state import load_state

ODDS = {
    "refuse": 27,
    "timeout": 12,
    "missing": 12,
    "unmanaged": 10,
    "reachable": 12,
    "cancel": 5,
    "stop_twice": 5,
    "live": 6,
    "mock": 5,
    "history": 6,
}
RESTART = CustodianAction.RESTART_SERVICE
REPLACE = CustodianAction.REPLACE_SERVICE
ESCALATE = CustodianAction.ESCALATE


class Boundary:
    """Replace only the connection, child and wall-clock delays."""

    def __init__(self):
        self.action = "live"
        self.trace = []
        self.alive = set()
        self.pid = 0
        self.probes = 0
        self.responds = False

    async def spawn(self, *args, **kwargs):
        if self.action == "missing":
            self.trace.append("launch failed")
            raise FileNotFoundError("executable missing")
        self.pid += 1
        child = SimpleNamespace(pid=self.pid, returncode=None)

        self.trace.append(("started", child.pid))
        self.alive.add(child.pid)

        def terminate():
            self.trace.append(("terminated", child.pid))
            self.alive.remove(child.pid)
            child.returncode = -15

        child.terminate = terminate
        child.wait = self.finish
        return child

    async def finish(self, *args):
        return 0

    async def connect(self, host, port):
        self.probes += 1
        if self.action == "timeout":
            raise TimeoutError
        if not self.responds:
            raise ConnectionRefusedError
        return None, SimpleNamespace(close=lambda: None, wait_closed=self.finish)


async def interrupt(monitor, action):
    """Let one complete cycle run, then interrupt at the poll delay."""
    waiting = asyncio.Event()
    resume = asyncio.Event()

    async def delay(seconds):
        waiting.set()
        await resume.wait()

    with patch("baton.custodian.asyncio", SimpleNamespace(sleep=delay)):
        task = asyncio.create_task(monitor.run())
        async with asyncio.timeout(2):
            await waiting.wait()
            assert monitor.is_running
            if action == "cancel":
                task.cancel()
            else:
                monitor.stop()
                monitor.stop()
                resume.set()
            with suppress(asyncio.CancelledError):
                await task
        assert task.done() and task.cancelled() == (action == "cancel")
        assert not monitor.is_running


async def play(actions, directory, io):
    node = NodeSpec(name="n", port=14002, proxy_mode="tcp")
    adapter = Adapter(node)
    state = CircuitState()
    manager = LifecycleManager(directory)
    # Supply the same board as up(), without starting listeners.
    manager._circuit = CircuitSpec(nodes=[node])
    manager._adapters = {"n": adapter}
    manager._state = state
    monitor = Custodian(manager.adapters, state, lifecycle=manager)
    observer = Custodian(manager.adapters, state)
    await manager.slot("n", "./run")
    kind, status, failures = "live", NodeStatus.ACTIVE, 0
    history = {monitor: [], observer: []}

    for action in actions:
        io.action = action
        io.trace.clear()
        io.probes = 0
        old_pid = manager._process_mgr.get_pid("n")
        current = observer if action == "unmanaged" else monitor
        before = len(history[current])
        expected = None
        success = False
        returned = []
        if action in ("live", "mock"):
            if action == "live":
                await manager.slot("n", "./run")
            else:
                await manager.slot_mock("n")
                targets = compute_mock_backends(manager._circuit, set())
                adapter.set_backend(targets["n"])
                state.adapters["n"].status = NodeStatus.ACTIVE
            kind, status, failures = action, NodeStatus.ACTIVE, 0
        elif action == "history":
            current.events.clear()
        else:
            io.responds = action == "reachable" and (kind == "mock" or old_pid is not None)
            if action in ("cancel", "stop_twice"):
                await interrupt(current, action)
                returned = current.events[before:]
            else:
                returned = await current.check_once()

            assert io.probes == int(kind != "empty")
            if kind == "empty":
                verdict = "unknown"
            elif io.responds:
                verdict, status, failures = "healthy", NodeStatus.ACTIVE, 0
            else:
                verdict = "unhealthy"
                failures += 1
                if failures >= 3:
                    expected = ESCALATE if kind == "mock" else RESTART
                    if kind == "live" and failures >= 6:
                        expected = REPLACE
                    success = current is monitor and expected != ESCALATE
                    if expected == RESTART and action == "missing":
                        success = False
                    if not success:
                        status = NodeStatus.FAULTED
                    elif expected == REPLACE:
                        kind, status, failures = "empty", NodeStatus.LISTENING, 0
                    else:
                        status, failures = NodeStatus.ACTIVE, 0
            if not success:
                result = state.adapters["n"]
                assert result.last_health_check and result.last_health_verdict == verdict
            if expected == RESTART and current is monitor:
                new_pid = manager._process_mgr.get_pid("n")
                if success:
                    assert new_pid not in (None, old_pid)
                    assert io.trace == [("started", new_pid), ("terminated", old_pid)]
                else:
                    assert io.trace == ["launch failed"]
                    assert new_pid == old_pid
                    assert io.alive == {old_pid}
            elif expected == REPLACE and success:
                assert io.trace == [("terminated", old_pid)]
            else:
                assert not io.trace

        assert len(returned) == int(expected is not None)
        if returned:
            event = returned[0]
            assert event.node_name == "n" and event.action == expected
            assert event.success == success and event.detail
            if current is observer:
                assert "No lifecycle" in event.detail
            elif expected == RESTART and not success:
                assert "executable missing" in event.detail
            history[current].append(event.model_copy(deep=True))
        for owner, saved in history.items():
            assert owner.events == saved and not owner.is_running
        actual = state.adapters["n"]
        assert (actual.status, actual.consecutive_failures) == (status, failures)
        assert actual.service.is_mock == (kind != "live")
        assert adapter.backend.is_configured == (kind != "empty")
        pid = manager._process_mgr.get_pid("n")
        if kind == "live":
            assert pid == actual.service.pid
            assert io.alive == {pid}
        else:
            assert pid is None
            assert not io.alive
        stored = load_state(directory)
        assert stored is not None and stored.adapters["n"].service == actual.service
        assert stored.live_nodes == state.live_nodes == (["n"] if kind == "live" else [])


async def run(directory: Path, actions: list[str]):
    io = Boundary()
    with (
        patch("asyncio.open_connection", io.connect),
        patch("asyncio.create_subprocess_exec", io.spawn),
        patch("baton.lifecycle.asyncio", SimpleNamespace(sleep=io.finish)),
    ):
        await play(actions, directory, io)


def test_restart_starts_replacement_before_terminating_old_process(project_dir: Path):
    asyncio.run(run(project_dir, ["refuse"] * 3))


def test_missing_executable_preserves_running_process(project_dir: Path):
    asyncio.run(run(project_dir, ["refuse", "refuse", "missing"]))


def test_cancel_during_poll_clears_running_flag(project_dir: Path):
    asyncio.run(run(project_dir, ["cancel"]))


def test_stop_twice_during_poll(project_dir: Path):
    asyncio.run(run(project_dir, ["stop_twice"]))


def test_timeout_streak_resets_on_health(project_dir: Path):
    asyncio.run(run(project_dir, ["timeout", "timeout", "reachable", "timeout"]))


def test_unmanaged_failures_recover_on_health(project_dir: Path):
    asyncio.run(run(project_dir, ["unmanaged"] * 6 + ["history", "reachable"]))


def test_fallback_at_six_leaves_no_target(project_dir: Path):
    asyncio.run(run(project_dir, ["unmanaged"] * 5 + ["refuse", "reachable", "history"]))


def test_repeated_launch_failures_lead_to_fallback(project_dir: Path):
    asyncio.run(run(project_dir, ["refuse"] * 2 + ["missing"] * 4 + ["reachable"]))


def test_failing_mock_escalates(project_dir: Path):
    asyncio.run(run(project_dir, ["mock"] + ["refuse"] * 3 + ["history", "reachable"]))


def test_seeded_recovery(project_dir: Path):
    async def batch():
        # Seed 18 reaches fallback after repeated launch failures.
        for seed in (0, 1, 2, 3, 4, 5, 6, 7, 8, 18):
            actions = random.Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
            await run(project_dir / str(seed), actions)

    start = time.monotonic()
    asyncio.run(asyncio.wait_for(batch(), timeout=30))
    assert time.monotonic() - start < 30
