"""Offline route lock sequences across live and mock replacements."""

from __future__ import annotations

import asyncio
import io
import json
import random
import time
from contextlib import redirect_stdout
from itertools import count
from pathlib import Path

import pytest

from baton.cli import main as cli_main
from baton.config import save_circuit
from baton.lifecycle import LifecycleManager
from baton.routing import ab_split, header_route
from baton.schemas import CircuitConfig, NodeSpec, service_port_for
from baton.state import load_state, read_jsonl


NODE = NodeSpec(name="n", port=17001, role="ingress")
SPEC = CircuitConfig(nodes=[NODE])
PORT = service_port_for(NODE.port)
HOST = "127.0.0.1"
ROUTES = {
    "split": ab_split(HOST, 31001, 31002),
    "header": header_route(
        [("a", HOST, 31001), ("b", HOST, 31002)], "X-Test", [("1", "b")], "a"
    ),
}
ODDS = {
    "lock": 12, "unlock": 11, "split": 9, "header": 7, "clear": 5,
    "swap": 12, "slot": 8, "race": 8, "cancel": 5, "mock": 5,
    "backend": 5, "truncated": 4, "missing": 4, "show": 5,
}


class _Child:
    """Inert process handle. The real process manager owns the registry and stop logic."""

    stdout = stderr = returncode = None

    def __init__(self, pid):
        self.pid = pid

    def terminate(self):
        self.returncode = -15

    async def wait(self):
        return self.returncode


class _Stream:
    def __init__(self, data=b""):
        self.data = data

    async def readuntil(self, sep):
        return self.data

    def write(self, data):
        self.data += data

    async def drain(self):
        pass

    def close(self):
        pass


async def _respond(host, port):
    assert host == HOST and port in (31001, 31002)
    return _Stream(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"), _Stream()


async def _listen(*args, **kwargs):
    return None


async def _immediate(awaitable, timeout):
    return await awaitable


def _finish(coro):
    """Only the simulated startup pause yields. No socket-backed event loop needed."""
    try:
        while True:
            yielded = coro.send(None)
            assert yielded is None
    except StopIteration as done:
        return done.value


def _probe(adapter):
    out = _Stream()
    request = _Stream(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    _finish(adapter._handle_http_connection(request, out))
    return int(out.data.split()[1])


def _show(path):
    with redirect_stdout(io.StringIO()) as out:
        rc = cli_main(["route", "show", "n", "--dir", str(path)])
    assert rc == 0
    body = out.getvalue().strip()
    return None if "single backend" in body else json.loads(body)


def _step(mgr: LifecycleManager, action: str):
    adapter = mgr.adapters["n"]
    control = mgr._controls["n"]
    processes = mgr._process_mgr
    path = mgr.project_dir
    before = mgr.state.model_copy(deep=True)
    pid = processes.get_pid("n")
    port = adapter.backend.port
    route = adapter.routing.model_dump(mode="json") if adapter.routing else None
    locked = bool(route and route["locked"])
    events = read_jsonl(path, "events.jsonl")
    rejection = None
    event = None
    interleave = action == "race" and route and not locked

    if action == "missing" or (action in ("lock", "unlock") and not route):
        rejection = ValueError
    elif locked and action in (*ROUTES, "clear", "swap", "slot", "race", "cancel", "mock"):
        rejection = RuntimeError
    elif interleave:
        rejection = RuntimeError
    elif action == "cancel":
        rejection = asyncio.CancelledError

    try:
        if action in ROUTES:
            config = ROUTES[action]
            mgr.set_routing("n", config)
            route = config.model_dump(mode="json")
        elif action == "clear":
            _finish(mgr.apply(SPEC))
            route = None
        elif action in ("lock", "unlock", "missing"):
            if action == "unlock":
                mgr.unlock_routing("n")
            else:
                mgr.lock_routing("x" if action == "missing" else "n")
            assert route is not None
            route = dict(route, locked=action == "lock")
        elif action == "backend":
            body = json.dumps({"host": HOST, "port": PORT + 2}).encode()
            code, _ = control._handle_set_backend(body)
            assert code == (423 if locked else 200), "backend status"
            if not locked:
                port = PORT + 2
        elif action == "truncated":
            assert control._handle_set_routing(b'{"targets":')[0] == 400, "bad JSON"
        elif action == "show":
            assert _show(path) == route, "listing"
        elif action == "mock":
            _finish(mgr.slot_mock("n"))
            port = 0
            pid = None
        else:
            slot = action == "slot"
            operation = mgr.slot("n", "sleep 62") if slot else mgr.swap("n", "sleep 63")
            if interleave or (action == "cancel" and not locked):
                # Suspend at the real startup await, before drain and set_backend.
                yielded = operation.send(None)
                assert yielded is None
                assert processes.get_pid("n__swap") is not None
                if interleave:
                    assert _probe(adapter) == 200
                    mgr.lock_routing("n")
                    assert _probe(adapter) == 200
                    route = dict(route, locked=True)
                else:
                    operation.throw(asyncio.CancelledError())
            _finish(operation)
            port = PORT
            event = "deploy" if slot else "swap"
            new_pid = processes.get_pid("n")
            assert new_pid and new_pid != pid, "replacement"
            pid = new_pid
    except (ValueError, RuntimeError, asyncio.CancelledError) as exc:
        assert type(exc) is rejection, f"unexpected {exc!r}"
        if rejection is RuntimeError:
            assert "locked" in str(exc), "wrong rejection"
    else:
        assert rejection is None, "missing rejection"

    saved = load_state(path)
    assert saved is not None
    assert mgr.state == saved, "memory differs from disk"
    assert saved.adapters["n"].service.pid == (pid or 0), "wrong saved pid"
    assert adapter.backend.port == port, "wrong backend"
    live = adapter.routing.model_dump(mode="json") if adapter.routing else None
    assert live == route, "live route"
    status = json.loads(control._handle_status())
    assert status.get("routing_locked") == (route and route["locked"]), "status lock"
    if route:
        assert json.loads(control._handle_routing()) == route, "control route"
    after = read_jsonl(path, "events.jsonl")
    assert after[:len(events)] == events, "history changed"
    added = [e["type"] for e in after[len(events):]]
    assert added == ([event] if event else []), "event count"
    if rejection and not interleave:
        assert saved == before, "rejection changed state"
    assert processes.get_pid("n") == pid, "lost running process"
    if interleave:
        responses = [_probe(adapter) for _ in range(2)]
        assert responses == [200, 200], f"after lock {responses}"
    assert processes.is_running("n") == (pid is not None)
    if action in ("slot", "swap", "mock", "race"):
        assert _show(path) == route, "listing disagrees with live route"
    assert saved.adapters["n"].routing_config == route


@pytest.fixture
def offline(monkeypatch):
    ids = count(1)
    sleep = asyncio.sleep

    async def start(*args, **kwargs):
        return _Child(next(ids))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    monkeypatch.setattr(asyncio, "start_server", _listen)
    monkeypatch.setattr(asyncio, "open_connection", _respond)
    monkeypatch.setattr(asyncio, "wait_for", _immediate)
    monkeypatch.setattr(asyncio, "sleep", lambda delay: sleep(0))


def _live_node(path: Path) -> LifecycleManager:
    path.mkdir(exist_ok=True)
    save_circuit(SPEC.to_circuit_spec(), path)
    mgr = LifecycleManager(path)
    _finish(mgr.up())
    _finish(mgr.slot("n", "sleep 61"))
    assert mgr._process_mgr.is_running("n")
    return mgr


@pytest.fixture
def routed(project_dir: Path, offline) -> LifecycleManager:
    mgr = _live_node(project_dir)
    _step(mgr, "split")
    return mgr


def test_lock_during_swap_keeps_serving(routed):
    _step(routed, "race")


@pytest.mark.parametrize("change_route, desired", [(False, "split"), (True, "split"), (True, "header")])
def test_reapply_routing_after_swap(routed, change_route, desired):
    config = CircuitConfig(nodes=[NODE], routing={"n": ROUTES[desired]})
    _finish(routed.swap("n", "sleep 62"))
    adapter = routed.adapters["n"]
    if change_route:
        body = ROUTES["header"].model_dump_json().encode()
        status, _ = routed._controls["n"]._handle_set_routing(body)
        assert status == 200
        assert adapter.routing == ROUTES["header"]

    expected = ROUTES[desired].model_dump(mode="json")
    for _ in range(2):
        _finish(routed.apply(config))
        assert adapter.routing == ROUTES[desired]
        assert load_state(routed.project_dir).adapters["n"].routing_config == expected
        assert _show(routed.project_dir) == expected


@pytest.mark.parametrize("other", ["peer", "n__swap"])
def test_rejected_swap_preserves_node_added_during_startup(routed, other):
    swap = routed.swap("n", "sleep 62")
    assert swap.send(None) is None
    config = CircuitConfig(
        nodes=[NODE, NodeSpec(name=other, port=17002)],
        routing={"n": ROUTES["split"]},
    )
    _finish(routed.apply(config))
    slot = routed.slot(other, "sleep 63")
    assert slot.send(None) is None
    child = routed._process_mgr.processes[other]
    routed.lock_routing("n")
    with pytest.raises(RuntimeError, match="locked"):
        _finish(swap)
    _finish(slot)

    assert _probe(routed.adapters["n"]) == 200
    assert child.process.returncode is None
    assert routed._process_mgr.get_pid(other) == child.pid == 3
    assert load_state(routed.project_dir).adapters[other].service.pid == child.pid


@pytest.mark.parametrize("other", ["peer", "n__swap"])
@pytest.mark.parametrize("interrupt", ["lock", "cancel"])
def test_interrupted_swap_preserves_concurrent_slot(project_dir: Path, offline, other, interrupt):
    spec = CircuitConfig(nodes=[NODE, NodeSpec(name=other, port=17002)])
    save_circuit(spec.to_circuit_spec(), project_dir)
    mgr = LifecycleManager(project_dir)
    _finish(mgr.up())
    _finish(mgr.slot("n", "sleep 61"))
    mgr.set_routing("n", ROUTES["split"])
    processes = mgr._process_mgr
    original = processes.processes["n"]
    swap = mgr.swap("n", "sleep 62")
    assert swap.send(None) is None
    candidate = next(info for info in processes.processes.values() if info is not original)
    slot = mgr.slot(other, "sleep 63")
    assert slot.send(None) is None
    second = processes.processes[other]

    if interrupt == "lock":
        mgr.lock_routing("n")
        with pytest.raises(RuntimeError, match="locked"):
            _finish(swap)
    else:
        with pytest.raises(asyncio.CancelledError):
            swap.throw(asyncio.CancelledError())
    _finish(slot)

    assert candidate.process.returncode is not None
    assert processes.processes["n"] is original
    assert processes.is_running("n")
    assert processes.is_running(other)
    assert processes.processes[other] is second
    assert load_state(project_dir).adapters[other].service.pid == second.pid


def test_overlapping_swap_cannot_replace_pending_candidate(routed):
    processes = routed._process_mgr
    first = routed.swap("n", "sleep 62")
    assert first.send(None) is None
    candidate = processes.processes["n__swap"]
    with pytest.raises(RuntimeError, match="already in progress"):
        _finish(routed.swap("n", "sleep 63"))
    assert processes.processes["n__swap"] is candidate
    assert candidate.process.returncode is None
    routed.lock_routing("n")
    with pytest.raises(RuntimeError, match="locked"):
        _finish(first)
    assert candidate.process.returncode is not None
    routed.unlock_routing("n")
    _step(routed, "swap")


def test_cancel_during_startup_stops_candidate(routed):
    processes = routed._process_mgr
    operation = routed.swap("n", "sleep 62")
    assert operation.send(None) is None
    candidate = processes.processes["n__swap"]
    with pytest.raises(asyncio.CancelledError):
        operation.throw(asyncio.CancelledError())
    assert candidate.process.returncode is not None
    assert "n__swap" not in processes.processes
    _step(routed, "swap")


def test_lock_during_drain_resumes_original_route(routed, monkeypatch):
    adapter = routed.adapters["n"]
    processes = routed._process_mgr
    original = processes.processes["n"]

    async def wait_for_connection():
        await asyncio.sleep(0)

    monkeypatch.setattr(adapter._drain_event, "wait", wait_for_connection)
    adapter._active_connections = 1
    operation = routed.swap("n", "sleep 62")
    assert operation.send(None) is None
    assert operation.send(None) is None
    assert adapter._draining
    routed.lock_routing("n")
    adapter._active_connections = 0
    with pytest.raises(RuntimeError, match="locked"):
        _finish(operation)
    assert processes.processes["n"] is original
    assert processes.is_running("n")
    assert "n__swap" not in processes.processes
    assert [_probe(adapter) for _ in range(2)] == [200, 200]


def test_locked_mock_preserves_process_and_saved_pid(routed):
    _step(routed, "lock")
    _step(routed, "mock")


@pytest.mark.parametrize("action", ["swap", "slot", "mock"])
@pytest.mark.parametrize("route", ["split", "header"])
def test_replacement_keeps_route_visible(routed, route, action):
    _step(routed, route)
    _step(routed, action)


@pytest.mark.parametrize("action", ["slot", "swap", "header", "clear", "backend"])
def test_repeated_locks_reject_changes_until_unlock(routed, action):
    for operation in ("lock", "lock", action, action, "unlock", "unlock", action):
        _step(routed, operation)


@pytest.mark.parametrize("action", ["lock", "unlock", "missing", "truncated", "cancel"])
def test_rejection_without_route_preserves_state(project_dir: Path, offline, action):
    _step(_live_node(project_dir), action)


def test_seeded_route_lock_sequences(project_dir: Path, offline):
    started = time.monotonic()
    failures = []
    for seed in range(10):
        actions = random.Random(seed).choices(
            list(ODDS), weights=list(ODDS.values()), k=50
        )
        mgr = _live_node(project_dir / str(seed))
        for index, action in enumerate(actions, 1):
            try:
                _step(mgr, action)
            except AssertionError as exc:
                failures.append(f"seed {seed}, step {index}, {action}: {exc}")
                # Continue on a clean circuit so one failure cannot corrupt later draws.
                mgr = _live_node(project_dir / f"{seed}-{index}")
    assert time.monotonic() - started < 30
    assert not failures, failures[0]
