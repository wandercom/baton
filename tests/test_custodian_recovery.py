"""Offline recovery checks through the TCP adapter and lifecycle manager."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from baton.adapter import Adapter
from baton.collapse import compute_mock_backends
from baton.custodian import Custodian
from baton.lifecycle import LifecycleManager
from baton.schemas import CircuitSpec, CircuitState, CustodianAction, NodeSpec, NodeStatus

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
        self.ports = {}
        self.ready = []
        self.saved = {}
        self.events = []
        self.pid = 0
        self.probes = 0
        self.responds = False

    def save_state(self, state, directory):
        self.saved[directory] = state.model_dump_json()

    def load_state(self, directory):
        return CircuitState.model_validate_json(self.saved[directory])

    async def spawn(self, *args, **kwargs):
        if self.action == "missing":
            self.trace.append("launch failed")
            raise FileNotFoundError("executable missing")
        self.pid += 1
        self.ports[self.pid] = int(kwargs["env"]["BATON_SERVICE_PORT"])
        child = SimpleNamespace(pid=self.pid, returncode=None)

        self.trace.append(("started", child.pid))
        if self.action == "exited":
            child.returncode = 1
        else:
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
        if len(self.alive) == 2:
            self.ready.append((port, self.alive.copy()))
            if self.action == "unready" or port != self.ports[self.pid]:
                raise ConnectionRefusedError
            return None, SimpleNamespace(close=lambda: None, wait_closed=self.finish)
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


async def setup(directory, node=None, command="./run"):
    node = node or NodeSpec(name="n", port=14002, proxy_mode="tcp")
    adapter = Adapter(node)
    state = CircuitState()
    manager = LifecycleManager(directory)
    # Supply the same board as up(), without starting listeners.
    manager._circuit = CircuitSpec(nodes=[node])
    manager._adapters = {"n": adapter}
    manager._state = state
    monitor = Custodian(manager.adapters, state, lifecycle=manager)
    observer = Custodian(manager.adapters, state)
    await manager.slot("n", command)
    return manager, monitor, observer, adapter, state


async def play(actions, directory, io):
    manager, monitor, observer, adapter, state = await setup(directory)
    kind, status, failures = "live", NodeStatus.ACTIVE, 0
    history = {monitor: [], observer: []}

    for action in actions:
        io.action = action
        io.trace.clear()
        io.ready.clear()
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
                    assert adapter.backend.port == io.ports[new_pid] != io.ports[old_pid]
                    assert io.ready == [(adapter.backend.port, {old_pid, new_pid})]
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
        stored = io.load_state(directory)
        assert stored is not None and stored.adapters["n"].service == actual.service
        assert stored.live_nodes == state.live_nodes == (["n"] if kind == "live" else [])


@contextmanager
def offline():
    io = Boundary()
    with (
        patch("asyncio.open_connection", io.connect),
        patch("asyncio.create_subprocess_exec", io.spawn),
        patch("baton.lifecycle.asyncio.sleep", io.finish),
        patch("baton.lifecycle._restart_port", lambda current: current + 1),
        patch("baton.lifecycle.save_state", io.save_state),
        patch("baton.dora.append_jsonl", lambda directory, name, event: io.events.append(event)),
    ):
        yield io


async def run(directory: Path, actions: list[str]):
    with offline() as io:
        await play(actions, directory, io)


@pytest.mark.parametrize("action, detail", [("unready", "not ready"), ("exited", "exited")])
def test_unready_replacement_preserves_incumbent(action, detail):
    async def check():
        with offline() as io:
            directory = Path("board")
            manager, monitor, _, adapter, state = await setup(directory)
            old = adapter.backend
            io.action = action
            for _ in range(3):
                events = await monitor.check_once()
            assert len(events) == 1 and events[0].action == RESTART
            assert not events[0].success and detail in events[0].detail
            assert adapter.backend == old
            assert io.alive == {1} and manager._process_mgr.get_pid("n") == 1
            assert state.adapters["n"].consecutive_failures == 3
            assert io.load_state(directory).adapters["n"].service.pid == 1
            assert len(io.events) == 1

    asyncio.run(check())


@pytest.mark.parametrize("node", [
    NodeSpec(name="n", port=14002, proxy_mode="http", contract="api.yaml"),
    NodeSpec(name="n", port=14002, proxy_mode="tcp"),
], ids=["http", "tcp"])
@pytest.mark.parametrize("startup", [0, 1])
def test_restart_allows_startup_retries(node, startup):
    async def check():
        with offline() as io:
            now = 0.0
            launched = {}
            failing = False

            async def sleep(seconds):
                nonlocal now
                now += seconds

            async def spawn(*args, **kwargs):
                child = await io.spawn(*args, **kwargs)
                launched[child.pid] = now
                return child

            async def connect(host, port):
                pid = next(p for p in io.alive if io.ports[p] == port)
                if (pid == 1 and failing) or (pid != 1 and now - launched[pid] < startup):
                    raise ConnectionRefusedError
                reader = asyncio.StreamReader()
                reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                reader.feed_eof()
                writer = SimpleNamespace(
                    write=lambda data: None, drain=io.finish,
                    close=lambda: None, wait_closed=io.finish,
                )
                return reader, writer

            with (
                patch("asyncio.sleep", sleep),
                patch("asyncio.create_subprocess_exec", spawn),
                patch("asyncio.open_connection", connect),
                patch("baton.compat._load_api_paths", return_value={"/health": {"GET": None}}),
            ):
                manager, monitor, _, adapter, state = await setup(
                    Path("board"), node, './run "$BATON_SERVICE_PORT"',
                )
                failing = True
                for _ in range(6):
                    await sleep(5)
                    await monitor.check_once()

            assert [(e.action, e.success) for e in monitor.events] == [(RESTART, True)]
            assert io.alive == {2} and manager._process_mgr.get_pid("n") == 2
            assert adapter.backend.port == io.ports[2]
            assert state.adapters["n"].status == NodeStatus.ACTIVE
            assert state.adapters["n"].consecutive_failures == 0

    asyncio.run(check())


def test_cancel_during_retirement_finishes_handoff():
    async def check():
        with offline() as io:
            directory = Path("board")
            manager, _, _, adapter, state = await setup(directory)
            retiring = asyncio.Event()
            release = asyncio.Event()
            child = manager._process_mgr.processes["n"].process
            terminate = child.terminate

            async def wait():
                await release.wait()
                terminate()
                return child.returncode

            child.terminate = retiring.set
            child.wait = wait
            async with asyncio.timeout(2):
                task = asyncio.create_task(manager.restart_service("n"))
                await retiring.wait()
                task.cancel()
                loop = asyncio.get_running_loop()
                loop.call_soon(task.cancel)
                loop.call_soon(release.set)
                with suppress(asyncio.CancelledError):
                    await task
            assert task.cancelled()
            assert io.alive == {2} and manager._process_mgr.get_pid("n") == 2
            assert adapter.backend.port == io.ports[2]
            assert state.adapters["n"].service.pid == 2
            assert io.load_state(directory).adapters["n"].service.pid == 2

    asyncio.run(check())


def test_stop_after_swap_logs_tracking_key(caplog):
    async def check():
        with offline():
            manager, _, _, _, _ = await setup(Path("board"))
            await manager.swap("n", "./run")
            caplog.clear()
            await manager._process_mgr.stop("n")
            assert "Stopped process for [n]: pid=2" in caplog.messages

    with caplog.at_level(logging.INFO, logger="baton.process"):
        asyncio.run(check())


def test_restart_starts_replacement_before_terminating_old_process():
    asyncio.run(run(Path("board"), ["refuse"] * 3))


def test_missing_executable_preserves_running_process():
    asyncio.run(run(Path("board"), ["refuse", "refuse", "missing"]))


def test_cancel_during_poll_clears_running_flag():
    asyncio.run(run(Path("board"), ["cancel"]))


def test_stop_twice_during_poll():
    asyncio.run(run(Path("board"), ["stop_twice"]))


def test_timeout_streak_resets_on_health():
    asyncio.run(run(Path("board"), ["timeout", "timeout", "reachable", "timeout"]))


def test_unmanaged_failures_recover_on_health():
    asyncio.run(run(Path("board"), ["unmanaged"] * 6 + ["history", "reachable"]))


def test_fallback_at_six_leaves_no_target():
    asyncio.run(run(Path("board"), ["unmanaged"] * 5 + ["refuse", "reachable", "history"]))


def test_repeated_launch_failures_lead_to_fallback():
    asyncio.run(run(Path("board"), ["refuse"] * 2 + ["missing"] * 4 + ["reachable"]))


def test_failing_mock_escalates():
    asyncio.run(run(Path("board"), ["mock"] + ["refuse"] * 3 + ["history", "reachable"]))


def test_seeded_recovery():
    async def batch():
        # Seed 18 reaches fallback after repeated launch failures.
        for seed in (0, 1, 2, 3, 4, 5, 6, 7, 8, 18):
            actions = random.Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
            await run(Path(str(seed)), actions)

    start = time.monotonic()
    asyncio.run(asyncio.wait_for(batch(), timeout=30))
    assert time.monotonic() - start < 30
