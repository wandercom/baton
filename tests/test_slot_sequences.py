"""Exercise lifecycle transitions through persistence and local CLI status."""

import asyncio
import random
from itertools import count
from unittest.mock import AsyncMock, Mock

import pytest

from baton.adapter import Adapter
from baton.adapter_control import AdapterControlServer
from baton.cli import main
from baton.config import load_circuit, save_circuit
from baton.lifecycle import LifecycleManager
from baton.schemas import CircuitSpec, CollapseLevel, EdgeSpec, NodeSpec, NodeStatus, service_port_for
from baton.state import load_state


@pytest.fixture
def simulated_runtime(monkeypatch):
    pids = count(10000)

    async def spawn(command, **kwargs):
        if command == "broken":
            raise OSError("simulated launch failure")
        return Mock(pid=next(pids), stdout=None, stderr=None, returncode=None,
                    wait=AsyncMock(return_value=0))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(Adapter, "start", AsyncMock())
    monkeypatch.setattr(AdapterControlServer, "start", AsyncMock())
    # Avoid real startup delays without changing the event loop's sleep.
    monkeypatch.setattr("baton.lifecycle.asyncio", Mock(wraps=asyncio, sleep=AsyncMock()))


@pytest.fixture
async def board(tmp_path, simulated_runtime, capsys):
    circuit = CircuitSpec(
        name="diamond",
        nodes=[NodeSpec(name=name, port=17000 + i) for i, name in enumerate("abcd")],
        edges=[EdgeSpec(source=s, target=t) for s, t in ("ab", "ac", "bd", "cd")],
    )
    save_circuit(circuit, tmp_path)
    manager = LifecycleManager(tmp_path)
    await manager.up(mock=True)
    original = manager.adapters

    def check(expected):
        stored = load_state(tmp_path)
        capsys.readouterr()
        assert main(["status", "--dir", str(tmp_path)]) == 0
        lines = capsys.readouterr().out.splitlines()
        node_lines = lines[:lines.index("  Edges:")]
        assert load_circuit(tmp_path) == circuit
        assert manager._circuit == circuit
        assert stored is not None
        assert stored == manager.state
        assert stored.circuit_name == circuit.name
        assert stored.adapters.keys() == manager.adapters.keys() == set("abcd")
        for name, adapter in manager.adapters.items():
            assert adapter is original[name]
            entry = stored.adapters[name]
            assert entry.node_name == name
            assert entry.status == (NodeStatus.ACTIVE if name in expected else NodeStatus.LISTENING)
            assert entry.service.is_mock == (name not in expected)
            assert entry.service.command == expected.get(name, "")
            assert entry.service.pid == (manager._process_mgr.get_pid(name) or 0)
            assert (entry.service.pid > 0) == (name in expected)
            if name in expected:
                assert adapter.backend.port == service_port_for(adapter.node.port)
            else:
                assert adapter.backend.port == 0
            rows = [line.split() for line in node_lines if line.strip().startswith(name + " ")]
            assert len(rows) == 1 and rows[0][-2] == entry.status

        level = CollapseLevel.PARTIAL
        if not expected:
            level = CollapseLevel.FULL_MOCK
        elif len(expected) == 4:
            level = CollapseLevel.FULL_LIVE
        assert sorted(stored.live_nodes) == sorted(expected)
        assert stored.collapse_level == level
        assert f"State:   {level}" in lines
        live = [line.split(":", 1)[1].strip() for line in lines if line.startswith("Live:")]
        assert live == ([", ".join(stored.live_nodes)] if expected else [])

    try:
        check({})
        yield manager, check
    finally:
        await manager.down()


@pytest.mark.parametrize("swap", [False, True])
async def test_down_clears_live_status(tmp_path, simulated_runtime, capsys, swap):
    circuit = CircuitSpec(name="single", nodes=[NodeSpec(name="b", port=17001)])
    save_circuit(circuit, tmp_path)
    manager = LifecycleManager(tmp_path)
    await manager.up(mock=True)
    if swap:
        await manager.swap("b", "v2")
        assert manager.state.live_nodes == ["b"]
        assert manager.state.collapse_level == CollapseLevel.FULL_LIVE
    await manager.down()

    capsys.readouterr()
    assert main(["status", "--dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    stored = load_state(tmp_path)
    assert stored is not None
    assert stored == manager.state
    assert stored.adapters == {}
    assert manager._process_mgr.get_pid("b") is None
    assert stored.live_nodes == []
    assert stored.collapse_level == CollapseLevel.FULL_MOCK
    assert "State:   full_mock" in lines
    assert not any(line.startswith("Live:") for line in lines)


@pytest.mark.parametrize("teardown", [False, True])
async def test_swap_during_shutdown(tmp_path, simulated_runtime, capsys, monkeypatch, teardown):
    circuit = CircuitSpec(name="single", nodes=[NodeSpec(name="b", port=17001)])
    save_circuit(circuit, tmp_path)
    manager = LifecycleManager(tmp_path)
    await manager.up(mock=True)
    started = asyncio.Event()
    resume = asyncio.Event()

    async def pause_startup(delay):
        started.set()
        await resume.wait()

    monkeypatch.setattr("baton.lifecycle.asyncio.sleep", pause_startup)
    pending = asyncio.create_task(manager.swap("b", "v2"))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        pid = manager._process_mgr.get_pid("b__swap")
        assert pid is not None
        if teardown:
            await manager.down()
        resume.set()
        await pending

        stored = load_state(tmp_path)
        assert stored is not None
        assert stored == manager.state
        assert manager._process_mgr.get_pid("b__swap") is None
        capsys.readouterr()
        assert main(["status", "--dir", str(tmp_path)]) == 0
        lines = capsys.readouterr().out.splitlines()
        if teardown:
            assert manager.adapters == {}
            assert manager._process_mgr.get_pid("b") is None
            assert stored.live_nodes == []
            assert stored.adapters == {}
            assert stored.collapse_level == CollapseLevel.FULL_MOCK
            assert "State:   full_mock" in lines
            assert not any(line.startswith("Live:") for line in lines)
        else:
            assert manager._process_mgr.get_pid("b") == stored.adapters["b"].service.pid == pid
            assert stored.live_nodes == ["b"]
            assert stored.collapse_level == CollapseLevel.FULL_LIVE
            assert "State:   full_live" in lines
            assert "Live:    b" in lines
    finally:
        resume.set()
        await asyncio.gather(pending, return_exceptions=True)
        await manager.down()


@pytest.mark.parametrize("overlap", [False, True])
async def test_swap_forwards_after_validation_retries(tmp_path, simulated_runtime, monkeypatch, overlap):
    (tmp_path / "api.yaml").write_text("paths: {/: {get: {}}}")
    node = NodeSpec(name="b", port=17001, contract="api.yaml")
    save_circuit(CircuitSpec(name="single", nodes=[node]), tmp_path)
    manager = LifecycleManager(tmp_path)
    await manager.up(mock=True)
    attempts = count(1)
    response = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"

    async def connect(host, port):
        attempt = next(attempts)
        if attempt < 3:
            raise ConnectionRefusedError
        if attempt == 3 and overlap:
            assert await manager.swap("b", "v3", validate=False) is None
        reader = asyncio.StreamReader()
        reader.feed_data(response)
        reader.feed_eof()
        return reader, Mock(spec=asyncio.StreamWriter)

    monkeypatch.setattr(asyncio, "open_connection", connect)
    try:
        assert await manager.swap("b", "v2") is None
        stored = load_state(tmp_path)
        assert stored is not None
        assert stored.adapters["b"].service.command == ("v3" if overlap else "v2")
        assert stored.adapters["b"].service.pid == manager._process_mgr.get_pid("b")
        assert stored.live_nodes == ["b"]
        assert stored.collapse_level == CollapseLevel.FULL_LIVE

        client = asyncio.StreamReader()
        client.feed_data(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        client.feed_eof()
        writer = Mock(spec=asyncio.StreamWriter)
        await manager.adapters["b"]._handle_http_connection(client, writer)
        writer.write.assert_called_once_with(response)
    finally:
        await manager.down()


async def test_swap_keeps_egress_mocked(tmp_path, simulated_runtime):
    circuit = CircuitSpec(
        name="payments",
        nodes=[
            NodeSpec(name="api", port=17000),
            NodeSpec(name="flumzot", port=17001, role="egress"),
        ],
    )
    save_circuit(circuit, tmp_path)
    manager = LifecycleManager(tmp_path)
    await manager.up(mock=True)
    try:
        await manager.slot("api", "v1")
        before = load_state(tmp_path)
        assert before is not None
        assert "api" in before.adapters
        assert "flumzot" in before.adapters
        assert before.live_nodes == ["api"]
        assert before.collapse_level == CollapseLevel.PARTIAL
        with pytest.raises(ValueError, match="Cannot swap.*egress"):
            await manager.swap("flumzot", "v2")
        assert load_state(tmp_path) == manager.state == before
        assert manager._process_mgr.get_pid("flumzot") is None
    finally:
        await manager.down()


@pytest.mark.parametrize("operation", ["slot", "swap"])
async def test_swap_live_node_keeps_single_membership(board, operation):
    manager, check = board
    await getattr(manager, operation)("b", "v2")
    check({"b": "v2"})
    await manager.swap("b", "v3")
    check({"b": "v3"})


async def test_swap_mock_then_restore(board):
    manager, check = board
    await manager.swap("b", "v2")
    check({"b": "v2"})
    await manager.slot_mock("b")
    check({})


@pytest.mark.parametrize("seed", range(10))
async def test_slot_sequence(board, seed):
    manager, check = board
    rng = random.Random(seed)
    expected = {}
    for step in range(50):
        name = rng.choice("abcd")
        action = rng.choices(("slot", "swap", "mock", "fail_swap"), weights=(3, 4, 3, 2))[0]
        command = f"v{step + 1}"
        try:
            if action == "fail_swap":
                before = load_state(manager.project_dir)
                backend = manager.adapters[name].backend
                with pytest.raises(OSError, match="simulated launch failure"):
                    await manager.swap(name, "broken")
                assert load_state(manager.project_dir) == before
                assert manager.adapters[name].backend is backend
            elif action == "mock":
                await manager.slot_mock(name)
                expected.pop(name, None)
            else:
                operation = manager.slot if action == "slot" else manager.swap
                await operation(name, command)
                expected[name] = command
            check(expected)
        except Exception as exc:
            exc.add_note(f"seed={seed}, step={step}, action={action}, node={name}")
            raise
