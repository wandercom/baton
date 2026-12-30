"""Seeded, socket-free collapse checks. Run from the repository root with PYTHONPATH=src."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from baton import cli, lifecycle
from baton.collapse import build_mock_server, compute_mock_backends
from baton.config import save_circuit
from baton.schemas import CircuitSpec, EdgeSpec, NodeRole, NodeSpec, NodeStatus, service_port_for
from baton.state import load_state

ODDS = {
    "none": 10, "a": 10, "b": 10, "both": 8, "role": 8, "port": 12,
    "reverse": 7, "contract": 7, "repeat": 6, "pair": 5,
    "unknown": 5, "run-b": 7, "run-both": 5,
}
SELECT = {"none": "", "a": "a", "b": "b", "both": "ab", "run-b": "b", "run-both": "ab"}
PORTS = (1024, 45535, 45536, 55000, 55001, 60535, 60536, 65535)


def actions(seed: int) -> list[str]:
    rng = random.Random(seed)
    result = []
    for _ in range(50):
        action = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
        result.append(str(rng.choice(PORTS)) if action == "port" else action)
    return result


@pytest.fixture
def project(project_dir: Path) -> Path:
    write_specs(project_dir)
    return project_dir


def write_specs(path: Path) -> None:
    for name in "ab":
        response = {"description": "ok", "content": {"application/json": {"example": name}}}
        spec = {
            "openapi": "3.0.0",
            "info": {"title": name, "version": "1"},
            "paths": {"/value": {"get": {"responses": {"200": response}}}},
        }
        (path / f"{name}.json").write_text(json.dumps(spec))


@dataclass
class Model:
    selected: str = ""
    port: int = 55001
    egress: bool = False
    reverse: bool = False
    contract: bool = True

    def change(self, action: str) -> CircuitSpec:
        self.selected = SELECT.get(action, self.selected)
        if action.isdigit():
            self.port = int(action)
        elif action == "role":
            self.egress = not self.egress
        elif action == "reverse":
            self.reverse = not self.reverse
        elif action == "contract":
            self.contract = not self.contract
        nodes = [
            NodeSpec(name="a", port=40000, role=NodeRole.INGRESS,
                     contract="a.json" if self.contract else ""),
            NodeSpec(name="b", port=self.port, contract="b.json",
                     role=NodeRole.EGRESS if self.egress else NodeRole.SERVICE),
        ]
        if self.reverse:
            nodes.reverse()
        return CircuitSpec(nodes=nodes, edges=[EdgeSpec(source="a", target="b")])

    def live(self, selected: str) -> set[str]:
        return set(selected) - ({"b"} if self.egress else set())

    def check_plan(self, path: Path, circuit: CircuitSpec, selected: str):
        before = circuit.model_dump()
        request = set(selected)
        server = build_mock_server(circuit, request, path)
        targets = compute_mock_backends(circuit, request)
        tables = server._route_tables
        expected = set("ab") - self.live(selected)
        assert request == set(selected)
        assert circuit.model_dump() == before
        assert set(targets) == expected
        assert set(tables) == {target.port for target in targets.values()}
        preferred = [service_port_for(node.port) for node in circuit.nodes]
        for node in circuit.nodes:
            if node.name not in expected:
                continue
            target = targets[node.name]
            assert target.host == "127.0.0.1"
            assert 1024 <= target.port <= 65535
            if len(set(preferred)) == len(preferred):
                assert target.port == service_port_for(node.port)
            routes = tables[target.port]
            if node.contract:
                assert routes.get("/value", {}).get("GET") == node.name
            else:
                assert routes.get("/health", {}).get("GET") == {"status": "ok"}
        assert len(tables) == len(expected)


class MemoryServer:
    def __init__(self, handler):
        self.handler = handler
        self.closes = 0

    def close(self):
        self.closes += 1

    async def wait_closed(self):
        assert self.closes == 1


def stream(data):
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


def sink(data):
    async def drain():
        pass

    return SimpleNamespace(write=data.extend, drain=drain, close=lambda: None, wait_closed=drain)


def command(
    path, circuit, selected, *, cancel=False, unavailable=None, fail_bind=False, during_run=None,
):
    """Snapshot the running circuit before the shutdown save can mask stale state."""
    save_circuit(circuit, path)
    mgr = lifecycle.LifecycleManager(path)
    listeners = {}
    result = SimpleNamespace(responses={}, connections=[], forwarded=bytearray())
    invalid = bool(set(selected) - set("ab"))
    live = set(selected) - {node.name for node in circuit.egress_nodes}
    args = argparse.Namespace(
        dir=str(path), live=",".join(selected),
        adapter_host="127.0.0.1", mock_host="127.0.0.1",
    )

    services = {}
    for node in sorted(circuit.nodes, key=lambda n: n.port):
        if node.name in live:
            port = service_port_for(node.port)
            if port in services:
                port = service_port_for(node.port, 1)
            services[port] = node.name

    async def listen(handler, host, port, **kwargs):
        if fail_bind and port == service_port_for(55001):
            raise OSError("second mock bind failed")
        assert port not in listeners
        listeners[port] = MemoryServer(handler)
        return listeners[port]

    async def connect(host, port):
        if unavailable == "refused" or host != "127.0.0.1" or port not in services:
            raise ConnectionRefusedError(port)
        if unavailable == "502":
            return stream(b"HTTP/1.1 502 Bad Gateway\r\n\r\n"), sink(result.forwarded)
        if hasattr(result, "saved"):
            result.connections.append((host, port))
        response = (
            f"HTTP/1.1 200 OK\r\nX-Node: {services[port]}\r\nContent-Length: 4\r\n\r\nlive"
        ).encode()
        return stream(response), sink(result.forwarded)

    async def observe(event):
        assert not invalid
        assert mgr.state is not None
        result.level = mgr.state.collapse_level
        result.live = set(mgr.state.live_nodes)
        result.saved = load_state(path)
        with redirect_stdout(io.StringIO()) as output:
            assert cli._cmd_status(args) == 0
        result.status = output.getvalue().splitlines()
        assert set(mgr.adapters) == set("ab")
        mocks = compute_mock_backends(circuit, live)
        assert set(mocks) == set("ab") - live
        for name, adapter in mgr.adapters.items():
            if name in live:
                request = stream(b"GET /value HTTP/1.1\r\nHost: localhost\r\n\r\n")
                data = bytearray()
                await listeners[adapter.node.port].handler(request, sink(data))
                result.responses[name] = bytes(data)
            else:
                assert adapter.backend.host == "127.0.0.1"
                assert adapter.backend.port == mocks[name].port
                assert adapter.backend.port in listeners
        if during_run:
            await during_run(mgr)
        if cancel:
            raise asyncio.CancelledError
        return True

    with (
        patch.object(lifecycle, "LifecycleManager", lambda directory: mgr),
        patch.object(asyncio, "start_server", listen),
        patch.object(asyncio, "open_connection", connect),
        patch.object(asyncio, "get_event_loop", return_value=Mock()),
        patch.object(asyncio.Event, "wait", observe),
        redirect_stdout(io.StringIO()) as log,
        redirect_stderr(io.StringIO()) as err,
    ):
        if fail_bind:
            with pytest.raises(OSError, match="second mock bind failed"):
                asyncio.run(cli._cmd_collapse(args))
            assert service_port_for(40000) in listeners
            assert not mgr.adapters
            assert all(server.closes == 1 for server in listeners.values())
            return
        code = asyncio.run(cli._cmd_collapse(args))

    assert not mgr.adapters
    assert all(server.closes == 1 for server in listeners.values())
    if unavailable:
        assert code == 1
        assert "unavailable" in err.getvalue()
        assert "collapsed" not in log.getvalue()
        return
    assert code == int(invalid)
    ports = {port for node in circuit.nodes for port in (node.port, node.management_port)}
    if invalid:
        assert "unknown nodes" in err.getvalue()
        assert set(listeners) <= ports
    else:
        assert ports <= set(listeners)
        assert result.live == live
        assert f"{len(live)} live, {2 - len(live)} mocked" in log.getvalue()
        for name in "ab":
            label = "live" if name in live else "mocked"
            assert f"  {name}: {label}" in log.getvalue().splitlines()
    result.ports = set(listeners)
    return result


def check_live(result, circuit):
    assert set(result.responses) == result.live
    for name, response in result.responses.items():
        assert f"X-Node: {name}\r\n".encode() in response
        assert response.startswith(b"HTTP/1.1 200")
        assert response.endswith(b"\r\n\r\nlive")
    assert result.forwarded.count(b"GET /value ") == len(result.live)
    expected = [
        ("127.0.0.1", service_port_for(node.port))
        for node in circuit.nodes if node.name in result.live
    ]
    if len({service_port_for(n.port) for n in circuit.nodes}) == len(circuit.nodes):
        assert sorted(result.connections) == sorted(expected)
    assert len(result.connections) == len(expected)
    assert all(host == "127.0.0.1" and 1024 <= port <= 65535 for host, port in result.connections)
    assert all(port not in result.ports for _, port in result.connections)


def check_status(result):
    assert result.saved is not None
    assert set(result.saved.live_nodes) == result.live
    assert set(result.saved.adapters) == set("ab")
    for name, adapter in result.saved.adapters.items():
        assert adapter.status == NodeStatus.ACTIVE
        assert adapter.service.is_mock == (name not in result.live)
    assert result.saved.collapse_level == result.level
    assert f"State:   {result.level}" in result.status
    lines = [line for line in result.status if line.startswith("Live:")]
    if result.live:
        assert len(lines) == 1
        assert set(lines[0].split(":", 1)[1].strip().split(", ")) == result.live
    else:
        assert not lines


@pytest.mark.parametrize("name", ["a", "b"])
def test_restore_running_targets_after_port_collision(project, name):
    circuit = Model().change("55000")

    async def exercise(mgr):
        args = argparse.Namespace(dir=str(project), node=name, service_cmd="test", skip_validate=True)
        adapter = mgr.adapters[name]
        original = adapter.backend
        assert mgr.adapters["a"].backend.port == 60001
        assert mgr.adapters["b"].backend.port == 60000

        async def post(host, port, path, payload):
            assert port == adapter.node.management_port
            assert path == "/backend"
            return mgr._controls[name]._handle_set_backend(json.dumps(payload).encode())

        with (
            patch.object(cli, "_control_post", post),
            patch.object(cli, "_owner_alive", return_value=True),
            patch("baton.process.ProcessManager", autospec=True) as process,
            patch.object(cli.socket, "socket") as sock,
            patch.object(asyncio, "sleep", AsyncMock()),
            patch.object(asyncio.Event, "wait", AsyncMock()),
            patch.object(asyncio, "get_running_loop", return_value=Mock()),
        ):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 30000)
            process.return_value.start.return_value = SimpleNamespace(pid=123)
            assert await cli._cmd_slot_attach(args, load_state(project)) == 0
            assert adapter.backend == original
            assert load_state(project).live_nodes == ["b"]
            if name == "b":
                assert await cli._cmd_unslot(args) == 1
                assert adapter.backend == original
                return
            status, _ = await post(
                "127.0.0.1", adapter.node.management_port, "/backend",
                {"host": "127.0.0.1", "port": 30000},
            )
            assert status == 200
            assert adapter.backend.port == 30000
            assert await cli._cmd_unslot(args) == 0
            assert adapter.backend == original

    command(project, circuit, "b", during_run=exercise)


@pytest.mark.parametrize("first", [1, 0])
def test_overlapping_attachments_restore_mock(project, first):
    node = NodeSpec(name="a", port=8001, role=NodeRole.INGRESS)
    save_circuit(CircuitSpec(nodes=[node]), project)
    mgr = lifecycle.LifecycleManager(project)
    args = argparse.Namespace(
        dir=str(project), node="a", service_cmd="test", skip_validate=True,
        live="", adapter_host="127.0.0.1", mock_host="127.0.0.1",
    )
    listeners = {}

    async def listen(handler, host, port, **kwargs):
        listeners[port] = MemoryServer(handler)
        return listeners[port]

    async def post(host, port, path, payload):
        assert path == "/backend"
        return mgr._controls["a"]._handle_set_backend(json.dumps(payload).encode())

    async def exercise(event):
        adapter = mgr.adapters["a"]
        assert adapter.backend.port == 28001
        loop = asyncio.get_running_loop()
        stops = [loop.create_future(), loop.create_future()]
        ready = [loop.create_future(), loop.create_future()]
        tasks = []

        async def wait_for_detach(event):
            index = len(tasks) - 1
            ready[index].set_result(None)
            await stops[index]

        with (
            patch.object(cli, "_control_post", post),
            patch("baton.process.ProcessManager", autospec=True) as process,
            patch.object(cli.socket, "socket") as sock,
            patch.object(asyncio, "sleep", AsyncMock()),
            patch.object(asyncio.Event, "wait", wait_for_detach),
            patch.object(loop, "add_signal_handler"),
        ):
            for i, port in enumerate((30000, 30001)):
                sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", port)
                process.return_value.start.return_value = SimpleNamespace(pid=port + 100)
                tasks.append(loop.create_task(cli._cmd_slot_attach(args, load_state(project))))
                await asyncio.wait((ready[i], tasks[i]), return_when=asyncio.FIRST_COMPLETED)
                assert not tasks[i].done()
                assert adapter.backend.port == port
            stops[first].set_result(True)
            assert await tasks[first] == 0
            remaining = adapter.backend.port
            stops[1 - first].set_result(True)
            assert await tasks[1 - first] == 0
            assert process.return_value.stop.await_count == 2
        assert adapter.backend.port == 28001
        assert listeners[28001].closes == 0
        assert remaining == 30001 - first
        saved = load_state(project)
        assert saved.adapters["a"].service.pid == 0
        assert saved.adapters["a"].service.is_mock
        assert saved.live_nodes == [] and saved.collapse_level == "full_mock"
        with redirect_stdout(io.StringIO()) as output:
            assert cli._cmd_status(args) == 0
        assert "State:   full_mock" in output.getvalue()
        assert "Live:" not in output.getvalue()
        return True

    with (
        patch.object(lifecycle, "LifecycleManager", lambda directory: mgr),
        patch.object(asyncio, "start_server", listen),
        patch.object(asyncio, "get_event_loop", return_value=Mock()),
        patch.object(asyncio.Event, "wait", exercise),
    ):
        assert asyncio.run(cli._cmd_collapse(args)) == 0
    assert all(server.closes == 1 for server in listeners.values())


def test_unslot_selected_live_without_mock(project):
    async def exercise(mgr):
        args = argparse.Namespace(dir=str(project), node="a")
        original = mgr.adapters["a"].backend

        async def post(host, port, path, payload):
            return mgr._controls["a"]._handle_set_backend(json.dumps(payload).encode())

        with patch.object(cli, "_control_post", post), patch.object(cli, "_owner_alive", return_value=True):
            assert await cli._cmd_unslot(args) == 1
        assert mgr.adapters["a"].backend == original
        assert load_state(project).live_nodes == ["a"]

    command(project, Model().change("1024"), "a", during_run=exercise)


def test_cancel_first_mock_close_releases_listeners(project):
    closed = MemoryServer.wait_closed
    interrupted = False

    async def interrupt(server):
        nonlocal interrupted
        await closed(server)
        if not interrupted:
            interrupted = True
            raise asyncio.CancelledError

    with patch.object(MemoryServer, "wait_closed", interrupt):
        command(project, Model().change("none"), "")
    assert interrupted


def test_second_mock_bind_releases_all_listeners(project):
    command(project, Model().change("none"), "", fail_bind=True)


@pytest.mark.parametrize("failure", ["refused", "502"])
def test_unreachable_live_backend_fails_startup(project, failure):
    command(project, Model().change("b"), "b", unavailable=failure)


def test_overlapping_live_ports_forward_to_distinct_services(project):
    circuit = Model().change("55000")
    check_live(command(project, circuit, "ab"), circuit)


def test_selected_backend_forwards_http(project):
    circuit = Model().change("b")
    check_live(command(project, circuit, "b"), circuit)


def test_status_during_partial_collapse(project):
    check_status(command(project, Model().change("b"), "b"))


def test_all_live_level(project):
    assert command(project, Model().change("both"), "ab").level == "full_live"


def test_overlapping_mock_ports_keep_both_contracts(project):
    model = Model()
    model.check_plan(project, model.change("55000"), "")


def test_unknown_selection_releases_listeners(project):
    command(project, Model().change("none"), "az")


def test_cancel_releases_adapters_and_mock(project):
    result = command(project, Model().change("role"), "ab", cancel=True)
    assert service_port_for(55001) in result.ports


def test_selected_egress_stays_mocked(project):
    result = command(project, Model().change("role"), "b")
    assert result.level == "full_mock"
    check_status(result)


def check_pair(pool, model, path, circuit):
    barrier = Barrier(2)

    def build(selected):
        barrier.wait(timeout=5)
        model.check_plan(path, circuit, selected)

    list(pool.map(build, (model.selected, "ab")))


def test_collapse_sequences(tmp_path):
    start = time.monotonic()
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in range(10):
            path = tmp_path / str(seed)
            path.mkdir()
            write_specs(path)
            model = Model()
            for step, action in enumerate(actions(seed), 1):
                circuit = model.change(action)
                try:
                    if action == "pair":
                        check_pair(pool, model, path, circuit)
                    else:
                        model.check_plan(path, circuit, model.selected)
                    if action == "unknown":
                        command(path, circuit, "z")
                    elif action in ("run-b", "run-both"):
                        result = command(
                            path, circuit, model.selected, cancel=action == "run-both",
                        )
                        assert result.live == model.live(model.selected)
                        levels = ("full_mock", "partial", "full_live")
                        assert result.level == levels[len(result.live)]
                        check_status(result)
                        check_live(result, circuit)
                except AssertionError as exc:
                    failures.append(f"seed={seed} step={step} action={action}: {exc}")
    assert time.monotonic() - start < 30
    assert not failures, "\n".join(failures[:5])
