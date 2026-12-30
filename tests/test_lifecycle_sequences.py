"""Replay lifecycle failures without opening sockets or signalling processes."""

import asyncio
import os
import random
import signal
from argparse import Namespace
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from baton import lifecycle
from baton.adapter import BackendTarget
from baton.cli import _cmd_down
from baton.config import save_circuit
from baton.schemas import (
    CircuitConfig,
    CircuitSpec,
    CircuitState,
    CollapseLevel,
    NodeSpec,
    NodeStatus,
    TaintConfig,
)
from baton.state import load_state


@pytest.fixture
def circuit(tmp_path, monkeypatch):
    node = NodeSpec(name="api", port=17001, management_port=27001)
    save_circuit(CircuitSpec(name="demo", nodes=[node]), tmp_path)
    listeners = {}

    class Listener:
        async def start(self):
            # Allow competing starts to reach the bind before either completes.
            await asyncio.sleep(0)
            if self.port in listeners:
                raise OSError(f"port {self.port} in use")
            listeners[self.port] = self

        async def stop(self):
            if listeners.get(self.port) is self:
                del listeners[self.port]

    class Adapter(Listener, lifecycle.Adapter):
        def __init__(self, node, ssl_context=None):
            super().__init__(node, ssl_context=ssl_context)
            self.port = node.port

    class Control(Listener):
        fault = None
        binding = asyncio.Event()
        resume = asyncio.Event()

        def __init__(self, adapter, security):
            self.adapter = adapter
            self.port = adapter.node.management_port

        async def start(self):
            if self.fault == "pause_api":
                if self.port == 27001:
                    self.binding.set()
                    await self.resume.wait()
                return await super().start()
            if self.port == 27002:
                assert listeners[17002] is self.adapter
                assert listeners[27001].adapter is listeners[17001]
                raise OSError("second control bind failed")
            assert listeners[17001] is self.adapter
            if self.fault == "bind_error":
                raise OSError("control bind failed")
            if self.fault == "cancel":
                asyncio.current_task().cancel()
                await asyncio.sleep(0)
            await super().start()

    monkeypatch.setattr(lifecycle, "Adapter", Adapter)
    monkeypatch.setattr(lifecycle, "AdapterControlServer", Control)
    return lifecycle.LifecycleManager(tmp_path), listeners, Control


def deny_signal(pid, sig):
    assert pid == os.getpid()
    if sig != 0:
        raise PermissionError


@asynccontextmanager
async def checked_action(seed, prefix, timeout):
    try:
        async with asyncio.timeout(timeout):
            yield
    except (Exception, asyncio.CancelledError, pytest.fail.Exception) as error:
        error.add_note(f"seed={seed}, actions={prefix}")
        raise


async def replay(circuit, actions, seed, timeouts=None):
    manager, listeners, control_type = circuit
    timeouts = timeouts or {}
    owners = {}
    snapshot = None

    for index, action in enumerate(actions):
        timeout = timeouts.get(action, 5)
        async with checked_action(seed, actions[:index + 1], timeout):
            denied_code = None
            if action == "down":
                await manager.down()
                owners = {}
                snapshot = None
            elif action == "invalid":
                with pytest.raises(ValueError, match="missing"):
                    await manager.slot("missing", "unused")
            elif action == "deny":
                with patch("os.kill", side_effect=deny_signal) as kill:
                    denied_code = await _cmd_down(Namespace(dir=manager.project_dir))
                kill.assert_any_call(os.getpid(), signal.SIGTERM)
            elif action in ("bind_error", "cancel"):
                before = manager.state.model_copy(deep=True) if manager.state else None
                persisted = load_state(manager.project_dir)
                with patch.object(control_type, "fault", action):
                    if action == "cancel":
                        # Cancel a child task so the replay can inspect cleanup.
                        with pytest.raises(asyncio.CancelledError):
                            await asyncio.create_task(manager.up())
                    else:
                        with pytest.raises(OSError, match="control bind failed"):
                            await manager.up()
                assert manager.state == before
                assert load_state(manager.project_dir) == persisted
            else:
                assert action in ("up", "race")
                attempts = 2 if action == "race" else 1
                results = await asyncio.gather(
                    *(manager.up() for _ in range(attempts)), return_exceptions=True
                )
                successes = [r for r in results if isinstance(r, CircuitState)]
                assert len(successes) == (0 if owners else 1), results
                assert all(isinstance(r, (CircuitState, OSError, RuntimeError)) for r in results)
                if successes:
                    owners = listeners.copy()
                    snapshot = successes[0].model_copy(deep=True)
                    assert set(owners) == {17001, 27001}
                    assert owners[27001].adapter is owners[17001]
                    assert snapshot.owner_pid == os.getpid()

            saved = load_state(manager.project_dir)
            if action == "deny":
                failed = isinstance(denied_code, int) and denied_code != 0
                assert (failed, saved) == (True, snapshot), f"down returned {denied_code!r}"
            expected = {"api"} if owners else set()
            assert listeners == owners
            assert manager.adapters == ({"api": owners[17001]} if owners else {})
            assert manager._controls == ({"api": owners[27001]} if owners else {})
            assert set(manager.state.adapters if manager.state else ()) == expected
            assert set(saved.adapters if saved else ()) == expected
            if snapshot is not None:
                assert manager.state == saved == snapshot


@pytest.mark.parametrize("error", [PermissionError(), OSError(5, "I/O error"), ProcessLookupError()])
async def test_shutdown_owner(circuit, error):
    manager, _, _ = circuit
    snapshot = (await manager.up()).model_copy(deep=True)
    with patch("os.kill", side_effect=error) as kill:
        code = await _cmd_down(Namespace(dir=manager.project_dir))
    assert kill.call_count == 1
    assert kill.call_args.args[0] == snapshot.owner_pid
    if isinstance(error, ProcessLookupError):
        assert code == 0
        assert load_state(manager.project_dir) is None
    else:
        assert code != 0
        assert load_state(manager.project_dir) == snapshot
        assert manager.state == snapshot


async def send_api_request(adapter):
    client = asyncio.StreamReader()
    client.feed_data(b"GET / HTTP/1.1\r\nHost: api\r\nX-Test: abcd1234\r\n\r\n")
    client.feed_eof()
    backend = asyncio.StreamReader()
    response = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"
    backend.feed_data(response)
    backend.feed_eof()
    writer = Mock(spec=asyncio.StreamWriter)
    adapter.set_backend(BackendTarget(port=18001))
    with patch("asyncio.open_connection", return_value=(backend, Mock(spec=asyncio.StreamWriter))):
        await adapter._handle_http_connection(client, writer)
    writer.write.assert_called_once_with(response)


@pytest.mark.parametrize("apply_worker, slot_worker, taint", [
    (False, False, False),
    (True, False, False),
    (True, True, False),
    (True, True, True),
])
async def test_apply_during_startup(circuit, apply_worker, slot_worker, taint):
    manager, listeners, control = circuit
    expected = {"api": 17001}
    control.fault = "pause_api"
    async with asyncio.timeout(5):
        async with asyncio.TaskGroup() as tasks:
            startup = tasks.create_task(manager.up())
            await control.binding.wait()
            if apply_worker:
                config = CircuitConfig(
                    name="demo",
                    nodes=[NodeSpec(name="worker", port=17002)],
                    taint=TaintConfig(enabled=taint),
                )
                with (
                    patch.object(lifecycle, "create_span_exporter", return_value=None),
                    patch("baton.audit_sidecar.AuditSidecar", autospec=True),
                ):
                    await manager.apply(config)
                expected["worker"] = 17002
                if slot_worker:
                    with (
                        patch.object(
                            manager._process_mgr, "start", return_value=SimpleNamespace(pid=4521)
                        ),
                        patch(
                            "baton.taint.CanaryGenerator._make_fingerprint",
                            side_effect=["abcd1234", "abcd1235", "abcd1236", "abcd1237", "abcd1238"],
                        ),
                    ):
                        await manager.slot("worker", "dummy")
            control.resume.set()
        state = startup.result().model_copy(deep=True)
        saved = load_state(manager.project_dir)
        if taint:
            registry = manager._taint_registry
            fingerprint = registry.all_canaries()[0].fingerprint
            manager._log_collector.handler("api", "stdout", fingerprint)
            assert len(registry.violations) == 1
        if slot_worker:
            api = listeners[17001]
            await send_api_request(api)
            violations = api.drain_taint_violations()
            if taint:
                assert [
                    (v.seed_node, v.observed_node, v.observed_in, v.fingerprint)
                    for v in violations
                ] == [("worker", "api", "request", "abcd1234")]
                assert len(registry.violations) == 2
            else:
                assert violations == []
        assert manager.state == saved == state
        assert state.live_nodes == (["worker"] if slot_worker else [])
        expected_level = CollapseLevel.PARTIAL if slot_worker else CollapseLevel.FULL_MOCK
        assert state.collapse_level == expected_level
        if slot_worker:
            worker = state.adapters["worker"]
            assert worker.status == NodeStatus.ACTIVE
            assert worker.service.pid == 4521
            assert not worker.service.is_mock
        nodes = {node.name: node.port for node in manager._circuit.nodes}
        adapters = manager.adapters
        controls = manager._controls.copy()
        bound = listeners.copy()
        await manager.down()
    assert listeners == {}
    assert nodes == expected
    assert adapters == {name: bound[port] for name, port in expected.items()}
    assert controls == {name: bound[port + 10000] for name, port in expected.items()}
    assert set(state.adapters) == set(expected)
    assert saved == state
    assert load_state(manager.project_dir).adapters == {}


async def test_second_control_failure(circuit):
    manager, listeners, _ = circuit
    nodes = [
        NodeSpec(name="api", port=17001, management_port=27001),
        NodeSpec(name="worker", port=17002, management_port=27002),
    ]
    save_circuit(CircuitSpec(name="demo", nodes=nodes), manager.project_dir)
    async with asyncio.timeout(5):
        with pytest.raises(OSError, match="second control bind failed"):
            await manager.up()
    assert listeners == {}
    assert manager.adapters == manager._controls == {}
    assert manager.state is None
    assert load_state(manager.project_dir) is None


@pytest.mark.parametrize("startup_delay", [False, True])
async def test_hung_action_reports_prefix(circuit, startup_delay):
    manager, _, _ = circuit
    start = manager.up

    async def delayed_start():
        if startup_delay:
            ready = asyncio.Event()
            asyncio.get_running_loop().call_soon(ready.set)
            await ready.wait()
        return await start()

    with (
        patch.object(manager, "up", delayed_start),
        patch.object(manager, "down", asyncio.Event().wait),
    ):
        with pytest.raises(TimeoutError) as caught:
            await replay(
                circuit, ("up", "down", "up"), seed=42, timeouts={"up": None, "down": 0}
            )
    assert "seed=42, actions=('up', 'down')" in caught.value.__notes__


@pytest.mark.parametrize("actions", [
    ("up", "deny"),
    ("bind_error",),
    ("cancel",),
    ("up", "up"),
])
async def test_lifecycle_regression(circuit, actions):
    await replay(circuit, actions, seed="minimal")


def weighted_actions(seed):
    rng = random.Random(seed)
    running = False
    actions = []
    for _ in range(50):
        # Inject control faults only when the adapter port is available.
        weights = {"up": 4, "down": 5, "race": 2, "invalid": 1}
        if running:
            weights["deny"] = 3
        else:
            weights.update(bind_error=3, cancel=3)
        action = rng.choices(list(weights), weights=list(weights.values()))[0]
        actions.append(action)
        if action in ("up", "race"):
            running = True
        elif action == "down":
            running = False
    return actions


@pytest.mark.parametrize("seed", range(10))
async def test_lifecycle_sequence(circuit, seed):
    await replay(circuit, weighted_actions(seed), seed)
