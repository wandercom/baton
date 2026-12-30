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
from unittest.mock import Mock, patch

import pytest

from baton import cli, lifecycle
from baton.collapse import build_mock_server, compute_mock_backends
from baton.config import save_circuit
from baton.schemas import CircuitSpec, EdgeSpec, NodeRole, NodeSpec, service_port_for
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

    return SimpleNamespace(write=data.extend, drain=drain, close=lambda: None)


def command(path, circuit, selected, *, cancel=False):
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

    async def listen(handler, host, port, **kwargs):
        assert port not in listeners
        listeners[port] = MemoryServer(handler)
        return listeners[port]

    async def connect(host, port):
        result.connections.append((host, port))
        response = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nlive"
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
        code = asyncio.run(cli._cmd_collapse(args))

    assert not mgr.adapters
    assert all(server.closes == 1 for server in listeners.values())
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
    for response in result.responses.values():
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
    assert result.saved.collapse_level == result.level
    assert f"State:   {result.level}" in result.status
    lines = [line for line in result.status if line.startswith("Live:")]
    if result.live:
        assert len(lines) == 1
        assert set(lines[0].split(":", 1)[1].strip().split(", ")) == result.live
    else:
        assert not lines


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
