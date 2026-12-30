"""Hot-swap state and overlapping requests with in-memory HTTP streams."""

from __future__ import annotations

import argparse
import asyncio
import re
from contextlib import asynccontextmanager
from functools import wraps
from unittest.mock import AsyncMock, MagicMock

import pytest

from baton import compat
from baton.adapter import BackendTarget
from baton.cli import _cmd_status
from baton.collapse import compute_mock_backends
from baton.config import load_circuit, save_circuit
from baton.lifecycle import LifecycleManager
from baton.routing import ab_split
from baton.schemas import CircuitSpec, CollapseLevel, NodeSpec, NodeStatus, RoutingConfig
from baton.state import load_state


def _reader(data):
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


def _run(test):
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return run


@pytest.fixture
def boot(project_dir, monkeypatch):
    manager = LifecycleManager(project_dir)
    listeners = {}
    launches = []
    endpoints = {}

    async def listen(handler, host, port, **kwargs):
        listeners[port] = handler
        return MagicMock(spec=asyncio.Server)

    async def launch(command, *args, **kwargs):
        launches.append(command)
        if command == "broken":
            raise FileNotFoundError(command)
        pid = 1000 + len(launches)
        port = kwargs["env"]["BATON_SERVICE_PORT"]
        if command == "python3" and args[:2] == ("-m", "http.server"):
            port = args[2]
        address = ("127.0.0.1", int(port))
        if address in endpoints.values() or address[1] in listeners:
            raise OSError("Address already in use")
        endpoints[pid] = address
        process = MagicMock(
            spec=asyncio.subprocess.Process,
            pid=pid,
            stdout=None,
            stderr=None,
            returncode=None,
        )

        async def exited():
            endpoints.pop(pid)
            process.returncode = 0
            return 0

        process.wait.side_effect = exited
        return process

    async def connect(host, port):
        pid = manager._process_mgr.get_pid("c__swap")
        if pid is None:
            pid = manager._process_mgr.get_pid("b__swap")
        if pid is None:
            pid = manager._process_mgr.get_pid("b")
        assert (host, port) == endpoints[pid]
        data = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
        return _reader(data), MagicMock(spec=asyncio.StreamWriter)

    monkeypatch.setattr(asyncio, "start_server", listen)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(asyncio, "open_connection", connect)

    async def get():
        target = manager.adapters["b"].backend
        pid = manager._process_mgr.get_pid("b")
        assert (target.host, target.port) == endpoints[pid]
        reader = _reader(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        writer = MagicMock(spec=asyncio.StreamWriter)
        await listeners[17001](reader, writer)
        assert writer.write.called
        assert writer.write.call_args_list[0].args[0].startswith(b"HTTP/1.1 200 ")

    async def start(contract=False, wired=True, partial=False, mock_port=None, sibling="c"):
        nodes = [NodeSpec(name="b", port=17001, contract="api.yaml" if contract else "")]
        if partial:
            nodes.append(NodeSpec(name=sibling, port=17002))
        if contract:
            (project_dir / "api.yaml").write_text("paths: {/: {get: {}}}\n")
        circuit = CircuitSpec(name="test", nodes=nodes)
        save_circuit(circuit, project_dir)
        await manager.up(mock=True)
        if wired:
            target = compute_mock_backends(circuit, live_nodes=set())["b"]
            if mock_port is not None:
                target = BackendTarget(host=target.host, port=mock_port)
            endpoints[None] = (target.host, target.port)
            manager.adapters["b"].set_backend(target)
        return manager, get, launches

    return start


def _status(manager, capsys, level, live):
    args = argparse.Namespace(dir=manager.project_dir, remote=None)
    assert _cmd_status(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"State:   {level}" in lines
    assert [line for line in lines if line.startswith("Live:")] == live


async def _live(manager, get, command="v2", level=CollapseLevel.FULL_LIVE):
    assert not manager.adapters["b"]._draining
    await get()
    await get()
    processes = manager._process_mgr.processes
    assert set(processes) == {"b"}
    assert manager._process_mgr.is_running("b")
    assert processes["b"].command == command
    state = load_state(manager.project_dir)
    assert state == manager.state
    assert set(state.adapters) == set(manager.adapters)
    assert state.adapters["b"].status == NodeStatus.ACTIVE
    service = state.adapters["b"].service
    assert not service.is_mock
    assert service.command == command
    assert service.pid == processes["b"].pid
    assert state.live_nodes == ["b"]
    assert state.collapse_level == level


def _down(manager, capsys):
    assert not manager.adapters
    assert not manager._process_mgr.processes
    state = load_state(manager.project_dir)
    assert state == manager.state
    assert not state.adapters
    assert state.live_nodes == []
    assert state.collapse_level == CollapseLevel.FULL_MOCK
    _status(manager, capsys, "full_mock", [])


def _snapshot(manager):
    adapter = manager.adapters["b"]
    state = load_state(manager.project_dir)
    assert state == manager.state
    processes = manager._process_mgr.processes
    return (
        load_circuit(manager.project_dir),
        adapter,
        adapter.node,
        (adapter.backend.host, adapter.backend.port),
        {name: (info.pid, info.command, info.process.returncode)
         for name, info in processes.items()},
        state.adapters,
        state.live_nodes,
        state.collapse_level,
    )


async def _unchanged(manager, get, before):
    assert not manager.adapters["b"]._draining
    assert _snapshot(manager) == before
    await get()


@_run
async def test_plain_swap(boot, capsys):
    manager, get, _ = await boot(wired=False)
    await manager.swap("b", "v2")
    _status(manager, capsys, "full_live", ["Live:    b"])
    await _live(manager, get)


@_run
async def test_swap_reuses_exited_service_port(boot):
    manager, get, _ = await boot(contract=True, wired=False)
    command = "python3 -m http.server 37001 --bind 127.0.0.1"
    await manager.slot("b", command)
    await manager._process_mgr.processes["b"].process.wait()
    assert not manager._process_mgr.is_running("b")

    assert await manager.swap("b", command) is None
    assert manager.adapters["b"].backend.port == 37001
    assert manager._process_mgr.get_pid("b") == 1002
    await _live(manager, get, command)


@_run
async def test_swap_preserves_running_service_port(boot):
    manager, get, _ = await boot(contract=True, wired=False)
    await manager.slot("b", "python3 -m http.server 37001 --bind 127.0.0.1")
    await manager.swap("b", "v2")
    assert manager.adapters["b"].backend.port != 37001
    await _live(manager, get)


@_run
async def test_repeated_swap_partial(boot):
    manager, get, _ = await boot(partial=True)
    for command in ("v2", "v3"):
        await manager.swap("b", command)
        await _live(manager, get, command, CollapseLevel.PARTIAL)


@_run
async def test_down_after_swap(boot, capsys):
    manager, _, _ = await boot(wired=False)
    await manager.swap("b", "v2")
    await manager.down()
    _down(manager, capsys)


@_run
async def test_down_during_startup(boot, capsys, monkeypatch):
    manager, _, _ = await boot(wired=False)
    started = asyncio.Event()
    start = manager._process_mgr.start

    async def notify(*args, **kwargs):
        info = await start(*args, **kwargs)
        started.set()
        return info

    monkeypatch.setattr(manager._process_mgr, "start", notify)
    async with asyncio.timeout(5):
        pending = asyncio.create_task(manager.swap("b", "v2"))
        await started.wait()
        assert manager._process_mgr.is_running("b__swap")
        await manager.down()
        try:
            await pending
        except (RuntimeError, asyncio.CancelledError):
            # Teardown may explicitly abort the pending swap.
            if asyncio.current_task().cancelling():
                raise
        _down(manager, capsys)


@asynccontextmanager
async def _paused_swap(manager, entered, release):
    async with asyncio.timeout(6):
        task = asyncio.create_task(manager.swap("b", "v2"))
        try:
            await entered.wait()
            assert not task.done()
            yield task
        finally:
            release.set()
            if not task.cancelled():
                await task


async def _refused(manager, launches, command):
    before = _snapshot(manager)
    draining = manager.adapters["b"]._draining
    async with asyncio.timeout(1):
        with pytest.raises((RuntimeError, ValueError)) as exc:
            await manager.swap("b", command, validate=False)
    message = str(exc.value).lower()
    assert re.search(r"\bb\b", message)
    assert "swap" in message
    assert re.search(r"in progress|underway|already swapping|ongoing", message)
    assert launches == ["v2"]
    assert _snapshot(manager) == before
    assert manager.adapters["b"]._draining == draining


@_run
async def test_overlap_during_validation(boot, monkeypatch):
    manager, get, launches = await boot(contract=True)
    entered, release = asyncio.Event(), asyncio.Event()
    validate = compat.validate_service_runtime

    async def pause(*args, **kwargs):
        result = await validate(*args, **kwargs)
        assert result.compatible
        entered.set()
        await release.wait()
        return result

    monkeypatch.setattr(compat, "validate_service_runtime", pause)
    async with _paused_swap(manager, entered, release):
        await _refused(manager, launches, "v3")
    await _live(manager, get)


@_run
async def test_overlap_after_two_refused_probes(boot, monkeypatch):
    manager, get, launches = await boot(contract=True)
    entered, release = asyncio.Event(), asyncio.Event()
    connect = asyncio.open_connection
    attempts = 0

    async def retry(host, port):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise ConnectionRefusedError
        if attempts == 3:
            entered.set()
            await release.wait()
        return await connect(host, port)

    monkeypatch.setattr(asyncio, "open_connection", retry)
    async with _paused_swap(manager, entered, release):
        await _refused(manager, launches, "v3")
    await _live(manager, get)


@pytest.mark.parametrize("command", [None, "v3", "broken"])
@_run
async def test_request_held_across_drain(boot, monkeypatch, command):
    manager, get, launches = await boot()
    await get()
    entered, release = asyncio.Event(), asyncio.Event()
    draining = asyncio.Event()
    connect = asyncio.open_connection
    adapter = manager.adapters["b"]
    drain = adapter.drain

    async def hold(host, port):
        connection = await connect(host, port)
        entered.set()
        await release.wait()
        return connection

    async def notify(timeout):
        draining.set()
        await drain(timeout=timeout)

    monkeypatch.setattr(adapter, "drain", notify)
    async with asyncio.timeout(6):
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "open_connection", hold)
            request = asyncio.create_task(get())
            await entered.wait()
        try:
            async with _paused_swap(manager, draining, release):
                assert adapter._draining
                assert not request.done()
                if command:
                    await _refused(manager, launches, command)
        finally:
            release.set()
            await request
    await _live(manager, get)


@pytest.mark.parametrize("live", [False, True])
@_run
async def test_launch_failure(boot, live):
    manager, get, _ = await boot()
    if live:
        await manager.swap("b", "v2")
    before = _snapshot(manager)
    with pytest.raises(FileNotFoundError):
        await manager.swap("b", "broken")
    await _unchanged(manager, get, before)
    if live:
        await _live(manager, get)


@pytest.mark.parametrize("contract", [True, False])
@_run
async def test_unreachable_replacement(boot, monkeypatch, contract):
    manager, get, _ = await boot(contract=contract)
    before = _snapshot(manager)
    with monkeypatch.context() as patch:
        probe = AsyncMock(side_effect=ConnectionRefusedError)
        patch.setattr(asyncio, "open_connection", probe)
        with pytest.raises(ValueError, match="unreachable"):
            await manager.swap("b", "v2")
        assert probe.await_count == 3
    await _unchanged(manager, get, before)


@_run
async def test_missing_contract_endpoint(boot, monkeypatch):
    manager, get, _ = await boot(contract=True)
    before = _snapshot(manager)

    async def missing(host, port):
        data = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
        return _reader(data), MagicMock(spec=asyncio.StreamWriter)

    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "open_connection", missing)
        with pytest.raises(ValueError, match="404"):
            await manager.swap("b", "v2")
    await _unchanged(manager, get, before)


@_run
async def test_cancel_during_drain(boot, monkeypatch):
    manager, get, _ = await boot()
    before = _snapshot(manager)
    entered, release = asyncio.Event(), asyncio.Event()
    adapter = manager.adapters["b"]
    drain = adapter.drain

    async def pause(timeout):
        await drain(timeout=timeout)
        entered.set()
        await release.wait()

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "drain", pause)
        async with _paused_swap(manager, entered, release) as task:
            assert adapter._draining
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    await _unchanged(manager, get, before)
    await manager.swap("b", "v3")
    await _live(manager, get, "v3")


@_run
async def test_drain_exception(boot, monkeypatch):
    manager, get, _ = await boot()
    before = _snapshot(manager)
    adapter = manager.adapters["b"]
    drain = adapter.drain

    async def fail(timeout):
        await drain(timeout=timeout)
        raise RuntimeError("drain interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "drain", fail)
        with pytest.raises(RuntimeError, match="drain interrupted"):
            await manager.swap("b", "v2")
    await _unchanged(manager, get, before)


@_run
async def test_swap_refuses_weighted_mock(boot):
    manager, get, launches = await boot()
    backend = manager.adapters["b"].backend
    routing = ab_split(backend.host, backend.port, backend.port)
    manager.set_routing("b", routing)
    before = _snapshot(manager)
    with pytest.raises(RuntimeError, match="routing"):
        await manager.swap("b", "v2")
    assert launches == []
    assert manager.adapters["b"].routing == routing
    await _unchanged(manager, get, before)


@_run
async def test_route_after_swap(boot):
    manager, _, _ = await boot()
    await manager.swap("b", "v2")
    adapter = manager.adapters["b"]
    await manager.route_ab("b", "v3")
    a, b = adapter.routing.targets
    assert (a.host, a.port) == (adapter.backend.host, adapter.backend.port)
    assert b.port != a.port
    assert manager._process_mgr.is_running("b__b")


@_run
async def test_retry_cancelled_down(boot, monkeypatch, capsys):
    manager, _, _ = await boot()
    adapter = manager.adapters["b"]
    server = adapter._server
    entered = asyncio.Event()

    async def pause(timeout):
        entered.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "drain", pause)
        async with asyncio.timeout(2):
            task = asyncio.create_task(manager.down())
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    await manager.down()
    server.close.assert_called_once()
    server.wait_closed.assert_awaited_once()
    _down(manager, capsys)


@_run
async def test_swap_does_not_resume_teardown(boot, monkeypatch, capsys):
    manager, _, _ = await boot()
    adapter = manager.adapters["b"]
    drain = adapter.drain
    swapping, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def pause(timeout):
        await drain(timeout=timeout)
        if not swapping.is_set():
            swapping.set()
            await closing.wait()
        else:
            closing.set()
            await release.wait()

    monkeypatch.setattr(adapter, "drain", pause)
    async with asyncio.timeout(4):
        swap = asyncio.create_task(manager.swap("b", "v2"))
        await swapping.wait()
        down = asyncio.create_task(manager.down())
        try:
            await swap
            assert adapter._draining
        finally:
            release.set()
            await down
    assert not adapter._draining
    _down(manager, capsys)


@pytest.mark.parametrize("cancel", [True, False])
@_run
async def test_retirement_holds_port_until_exit(boot, cancel):
    manager, get, _ = await boot(partial=True)
    manager.adapters["c"].set_backend(
        compute_mock_backends(load_circuit(manager.project_dir), live_nodes=set())["c"]
    )
    await manager.swap("b", "v2")
    old = manager._process_mgr.processes["b"].process
    port = manager.adapters["b"].backend.port
    entered, release = asyncio.Event(), asyncio.Event()
    exited = old.wait.side_effect

    async def wait():
        entered.set()
        await release.wait()
        return await exited()

    old.wait.side_effect = wait
    async with asyncio.timeout(5):
        task = asyncio.create_task(manager.swap("b", "v3"))
        await entered.wait()
        try:
            if cancel:
                task.cancel()
            else:
                await manager.swap("c", "other")
                assert manager.adapters["c"].backend.port != port
        finally:
            release.set()
            assert await task is None
    assert old.returncode == 0
    if cancel:
        await _live(manager, get, "v3", CollapseLevel.PARTIAL)
    else:
        assert set(load_state(manager.project_dir).live_nodes) == {"b", "c"}
        await get()


@_run
async def test_launcher_reserves_port_until_exit(boot):
    manager, _, _ = await boot(wired=False)
    processes = manager._process_mgr
    env = {"BATON_SERVICE_PORT": "37001"}
    first = await processes.start("first", "v1", env=env)
    first.process.terminate()
    with pytest.raises(OSError, match="Address already in use"):
        await processes.start("second", "v2", env=env)
    await processes.stop("first")
    await processes.start("second", "v2", env=env)
    assert processes.is_running("second")
    await manager.down()


@pytest.mark.parametrize("cancel", [True, False])
@_run
async def test_down_during_held_request(boot, monkeypatch, cancel):
    manager, get, _ = await boot(partial=True, mock_port=39001)
    await manager.slot("c", "v1")
    adapter = manager.adapters["b"]
    process = manager._process_mgr.processes["c"].process
    entered, release = asyncio.Event(), asyncio.Event()
    draining, stopping, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    connect, drain, exited = asyncio.open_connection, adapter.drain, process.wait.side_effect

    async def hold(host, port):
        connection = await connect(host, port)
        entered.set()
        await release.wait()
        return connection

    async def notify(timeout):
        draining.set()
        await drain(timeout=timeout)

    async def wait():
        stopping.set()
        try:
            await finish.wait()
        finally:
            await exited()
        return 0

    process.wait.side_effect = wait
    monkeypatch.setattr(adapter, "drain", notify)
    async with asyncio.timeout(6):
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "open_connection", hold)
            request = asyncio.create_task(get())
            await entered.wait()
        async with _paused_swap(manager, draining, release) as swap:
            assert adapter._draining
            down = asyncio.create_task(manager.down())
            await stopping.wait()
            if cancel:
                down.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await down
            else:
                finish.set()
            release.set()
            await request
        assert swap.result() is None
        if cancel:
            assert not adapter._draining
            await get()
            await get()
            assert load_state(manager.project_dir).live_nodes == []
            await manager.swap("b", "v3")
            await _live(manager, get, "v3", CollapseLevel.PARTIAL)
        else:
            await down
            assert not manager.adapters
            assert not adapter._draining


@_run
async def test_swap_with_single_routing(boot):
    manager, get, _ = await boot()
    routing = RoutingConfig()
    manager.set_routing("b", routing)
    await manager.swap("b", "v2")
    await _live(manager, get)
    assert manager.adapters["b"].routing == routing
    assert load_state(manager.project_dir).adapters["b"].routing_config == routing.model_dump()


@_run
async def test_swap_preserves_named_sibling(boot, monkeypatch):
    manager, _, _ = await boot(partial=True, sibling="b__swap")
    await manager.slot("b__swap", "v1")
    pid = manager._process_mgr.get_pid("b__swap")
    monkeypatch.setattr(compat, "service_reachable", AsyncMock(return_value=True))
    await manager.swap("b", "v2")
    assert manager._process_mgr.is_running("b__swap")
    assert manager._process_mgr.get_pid("b__swap") == pid
    state = load_state(manager.project_dir)
    assert state.adapters["b__swap"].service.pid == pid
    assert set(state.live_nodes) == {"b", "b__swap"}


@_run
async def test_canary_after_swap(boot):
    manager, _, _ = await boot()
    await manager.swap("b", "v2")
    adapter = manager.adapters["b"]
    await manager.start_canary("b", "v3")
    stable, candidate = adapter.routing.targets
    assert stable.port == adapter.backend.port
    assert candidate.port != stable.port
    assert manager._process_mgr.is_running("b__canary")


@_run
async def test_cancel_down_while_process_still_exiting(boot, capsys):
    manager, _, _ = await boot(partial=True)
    await manager.swap("b", "v2")
    adapter = manager.adapters["b"]
    server = adapter._server
    sibling = manager.adapters["c"]
    other_server = sibling._server
    process = manager._process_mgr.processes["b"].process
    entered, release = asyncio.Event(), asyncio.Event()
    exited = process.wait.side_effect

    async def wait():
        entered.set()
        await release.wait()
        return await exited()

    process.wait.side_effect = wait
    async with asyncio.timeout(3):
        task = asyncio.create_task(manager.down())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert process.returncode is None
        assert manager._process_mgr.processes["b"].process is process
        assert manager.adapters == {"c": sibling}
        assert not sibling._draining
        other_server.close.assert_not_called()
        assert adapter._draining or adapter._server is None
        state = load_state(manager.project_dir)
        assert state == manager.state
        assert set(state.adapters) == {"c"}
        assert state.live_nodes == []
        assert state.collapse_level == CollapseLevel.FULL_MOCK
        release.set()
        await manager.down()
    assert process.returncode == 0
    for listener in (server, other_server):
        listener.close.assert_called_once()
        listener.wait_closed.assert_awaited_once()
    assert not manager._closing
    _down(manager, capsys)


@pytest.mark.parametrize("exit_first", [True, False])
@_run
async def test_membership_on_sibling_swap(boot, capsys, exit_first):
    manager, _, _ = await boot(partial=True)
    await manager.swap("b", "v2")
    process = manager._process_mgr.processes["b"].process
    if exit_first:
        await process.wait()
    await manager.swap("c", "v3")
    state = load_state(manager.project_dir)
    assert state == manager.state
    assert state.live_nodes == (["c"] if exit_first else ["b", "c"])
    assert state.collapse_level == (CollapseLevel.PARTIAL if exit_first else CollapseLevel.FULL_LIVE)
    assert state.adapters["b"].status == (NodeStatus.FAULTED if exit_first else NodeStatus.ACTIVE)
    await manager.down()
    _down(manager, capsys)
