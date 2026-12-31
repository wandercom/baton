"""Offline routing changes through the running circuit owner."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import os
import random
import re
import ssl
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from baton import cli
from baton.adapter import BackendTarget
from baton.config import CONFIG_FILENAME, load_circuit_config
from baton.lifecycle import LifecycleManager
from baton.routing import ab_split
from baton.schemas import CollapseLevel, NodeStatus, management_port_for, service_port_for
from baton.state import BATON_DIR, STATE_FILE, load_circuit_spec, load_state

HOST = "127.0.0.1"
BOUND = "127.0.0.2"
TOKEN_ENV = "BATON_TEST_ROUTING_TOKEN"
TOKEN = "made-up-owner-token"


def _modules():
    return {
        name: module for name, module in sys.modules.copy().items()
        if name == "baton" or name.startswith("baton.")
    }


@contextmanager
def _separate_caller():
    """Give the CLI a fresh process-local registry, sharing only disk and transport."""
    with patch.dict(sys.modules), patch("os.getpid", return_value=os.getpid() + 1):
        for name in _modules():
            del sys.modules[name]
        from baton import cli as caller

        yield caller


class _Transport:
    """Bind real server callbacks and deliver HTTP over in-memory streams."""

    def __init__(self):
        self.pid = os.getpid()
        self.listeners = {}
        self.starts = []
        self.responses = []
        self.conflict = None

    async def start(self, handler, host, port, **kwargs):
        address = (host, port)
        self.starts.append(address)
        if address in self.listeners or address == self.conflict:
            raise OSError(errno.EADDRINUSE, "Address already in use")
        self.listeners[address] = (handler, _modules())
        server = MagicMock()
        server.is_serving.side_effect = lambda: address in self.listeners
        server.close.side_effect = lambda: self.listeners.pop(address, None)
        server.wait_closed = AsyncMock()
        return server

    async def connect(self, host, port, **kwargs):
        address = (host, port)
        assert address in self.listeners, address
        handler, modules = self.listeners[address]
        request = asyncio.StreamReader()
        response = asyncio.StreamReader()
        reply = bytearray()

        async def deliver():
            request.feed_eof()
            writer = MagicMock()
            writer.write.side_effect = reply.extend
            writer.drain = AsyncMock()
            writer.wait_closed = AsyncMock()
            if os.getpid() == self.pid:
                await handler(request, writer)
            else:
                with patch.dict(sys.modules, modules), patch("os.getpid", return_value=self.pid):
                    await handler(request, writer)
            self.responses.append((address, int(reply.split()[1])))
            response.feed_data(bytes(reply))
            response.feed_eof()

        client = MagicMock()
        client.write.side_effect = request.feed_data
        client.drain = deliver
        client.wait_closed = AsyncMock()
        return response, client


@pytest.fixture
def transport(monkeypatch):
    network = _Transport()
    monkeypatch.setattr(asyncio, "start_server", network.start)
    monkeypatch.setattr(asyncio, "open_connection", network.connect)
    return network


@pytest.fixture
def manager(project_dir: Path, transport):
    demo = project_dir / "demo"
    demo.mkdir()
    mgr = LifecycleManager(demo)
    try:
        yield mgr
    finally:
        asyncio.run(mgr.down())


def _split(pct, locked=False):
    return ab_split(HOST, 8001, 8002, pct).model_copy(update={"locked": locked})


def _write_config(mgr, routes, *, two=False, edge=False, auth=False, port=17001):
    nodes = [{"name": "n", "port": port}]
    if two:
        nodes.append({"name": "m", "port": 17002})
    data = {
        "name": "demo",
        "nodes": nodes,
        "routing": {name: _split(pct).model_dump(mode="json") for name, pct in routes.items()},
        "observability": {"sink": "null", "otlp_enabled": False},
    }
    if edge:
        data["edges"] = [{"source": "n", "target": "m", "policy": {"retries": 2}}]
    if auth:
        data["security"] = {"control": {"auth": True, "token_env": TOKEN_ENV}}
    (mgr.project_dir / CONFIG_FILENAME).write_text(yaml.safe_dump(data, sort_keys=False))


def _up(mgr, routes, *, host=HOST, **kwargs):
    _write_config(mgr, routes, **kwargs)
    config = load_circuit_config(mgr.project_dir)
    asyncio.run(mgr.up(adapter_host=host))
    for name, route in config.routing.items():
        mgr.set_routing(name, route)
    return config


def _set(node="n", pct=12):
    return [
        "route", "set", node, "--strategy", "weighted",
        "--targets", f"a:8001:{pct},b:8002:{100 - pct}",
    ]


def _run(mgr, args, *, separate=False, directory=None):
    argv = [*args, "--dir", str(directory or mgr.project_dir)]
    # A client of a running owner must never enter the foreground serving loop.
    with patch.object(asyncio.Event, "wait", side_effect=AssertionError("second owner")):
        if separate:
            with _separate_caller() as caller:
                code = caller.main(argv)
        else:
            code = cli.main(argv)
    assert isinstance(code, int)
    return code


async def _post(mgr, name, route):
    node = mgr.adapters[name].node
    status, _ = await cli._control_post(
        node.host, node.management_port, "/routing", route.model_dump(mode="json")
    )
    return status


def _assert_route(mgr, capsys, name, saved, live):
    expected = saved.model_dump(mode="json") if saved is not None else None
    assert mgr.state.adapters[name].routing_config == expected
    assert load_state(mgr.project_dir).adapters[name].routing_config == expected
    capsys.readouterr()
    assert _run(mgr, ["route", "show", name]) == 0
    output = capsys.readouterr().out
    if expected is None:
        assert "single backend" in output
    else:
        assert json.loads(output) == expected

    adapter = mgr.adapters[name]
    assert adapter.is_running
    assert adapter.routing == live
    rolls = iter(range(1, 101))
    with patch("baton.adapter.random.randint", lambda low, high: next(rolls)):
        for roll in range(1, 101):
            target, label = adapter._select_backend_named()
            if live is None:
                assert label is None
                assert target == BackendTarget(host=HOST, port=8001)
            else:
                use_a = roll <= live.targets[0].weight
                assert label == ("a" if use_a else "b"), roll
                assert target == BackendTarget(host=HOST, port=8001 if use_a else 8002), roll


@pytest.mark.parametrize("separate", [False, True])
def test_set_uses_bound_owner(manager, transport, monkeypatch, capsys, separate):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    _up(manager, {"n": 80}, host=BOUND, auth=True)
    starts = transport.starts.copy()
    _write_config(manager, {"n": 80}, port=17003)
    assert _run(manager, _set(), separate=separate) == 0
    assert transport.starts == starts
    if separate:
        assert ((BOUND, management_port_for(17001)), 200) in transport.responses
    _assert_route(manager, capsys, "n", _split(12), _split(12))
    for path in (manager.project_dir / BATON_DIR).rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes()


def test_wrong_control_token(manager, transport, monkeypatch, capsys):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    _up(manager, {"n": 80}, host=BOUND, auth=True)
    _write_config(manager, {"n": 80}, port=17003)
    before = load_state(manager.project_dir)
    monkeypatch.setenv(TOKEN_ENV, "wrong-test-token")
    assert _run(manager, _set(), separate=True) != 0
    assert ((BOUND, management_port_for(17001)), 401) in transport.responses
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", _split(80), _split(80))


@pytest.mark.parametrize("node", ["", "unknown"])
def test_exact_node_required(manager, capsys, node):
    _up(manager, {"n": 80, "m": 80}, two=True)
    before = load_state(manager.project_dir)
    assert _run(manager, _set(node), separate=True) != 0
    assert load_state(manager.project_dir) == before
    for name in ("n", "m"):
        _assert_route(manager, capsys, name, _split(80), _split(80))
    assert _run(manager, _set(), separate=True) == 0
    _assert_route(manager, capsys, "n", _split(12), _split(12))
    _assert_route(manager, capsys, "m", _split(80), _split(80))


@pytest.mark.parametrize("separate", [False, True])
def test_missing_parent_is_not_an_owner_alias(manager, transport, capsys, separate):
    _up(manager, {"n": 80}, two=True)
    missing = manager.project_dir / "missing"
    before = load_state(manager.project_dir)
    starts = transport.starts.copy()
    assert _run(manager, _set(), separate=separate, directory=missing / "..") != 0
    assert not missing.exists()
    assert transport.starts == starts
    assert not transport.responses
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", _split(80), _split(80))
    assert _run(manager, _set(), separate=separate) == 0
    _assert_route(manager, capsys, "n", _split(12), _split(12))
    assert manager.adapters["m"].routing is None
    assert load_state(manager.project_dir).adapters["m"] == before.adapters["m"]


def test_failed_replacement_and_retry(manager, capsys):
    _up(manager, {"n": 80})
    path = manager.project_dir / BATON_DIR / STATE_FILE
    before = path.read_bytes()
    replace = os.replace
    failed = False

    def interrupt(src, dst, **kwargs):
        nonlocal failed
        if Path(dst) == path and not failed:
            failed = True
            raise OSError(errno.ENOSPC, "No space left on device")
        return replace(src, dst, **kwargs)

    with patch("os.replace", interrupt):
        assert _run(manager, _set()) != 0
    assert failed
    assert path.read_bytes() == before
    _assert_route(manager, capsys, "n", _split(80), _split(80))
    assert _run(manager, _set()) == 0
    _assert_route(manager, capsys, "n", _split(12), _split(12))


def test_preview_live_drift_after_up(manager, capsys):
    _up(manager, {"m": 80}, two=True, edge=True)
    before = load_state(manager.project_dir)
    assert asyncio.run(_post(manager, "m", _split(6))) == 200
    capsys.readouterr()
    assert _run(manager, ["apply", "--dry-run"]) == 0
    output = capsys.readouterr()
    plan = (output.out + output.err).lower()
    assert not re.search(r"^\s*(re)?boot:", plan, re.MULTILINE)
    drift = re.search(r"\bm\b", plan) and "rout" in plan and "already converged" not in plan
    scoped = re.search(r"saved|persisted|on.disk|snapshot", plan) and re.search(
        r"only|live|based on|against|compared|relative to|according to|in (the )?(saved|persisted)",
        plan,
    )
    assert drift or scoped, plan
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "m", _split(80), _split(6))


@pytest.mark.parametrize("separate", [False, True])
def test_reapply_after_up_with_edge_policy(manager, transport, capsys, separate):
    _up(manager, {"m": 80}, two=True, edge=True)
    starts = transport.starts.copy()
    assert asyncio.run(_post(manager, "m", _split(6))) == 200
    _assert_route(manager, capsys, "m", _split(80), _split(6))
    assert _run(manager, ["apply"], separate=separate) == 0
    assert transport.starts == starts
    _assert_route(manager, capsys, "m", _split(80), _split(80))


@pytest.mark.parametrize("commands", [
    [["apply"], ["route", "clear", "n"]],
    [["route", "clear", "n"]],
])
def test_remove_live_only_split(manager, capsys, commands):
    _up(manager, {})
    manager.adapters["n"].set_backend(BackendTarget(host=HOST, port=8001))
    for command in commands:
        assert asyncio.run(_post(manager, "n", _split(58))) == 200
        _assert_route(manager, capsys, "n", None, _split(58))
        assert _run(manager, command, separate=True) == 0
        _assert_route(manager, capsys, "n", None, None)


@pytest.mark.parametrize("configured", [False, True])
def test_manager_apply_reconciles_live_routes(manager, capsys, configured):
    _write_config(manager, {"n": 80} if configured else {})
    config = load_circuit_config(manager.project_dir)
    asyncio.run(manager.apply(config))
    manager.adapters["n"].set_backend(BackendTarget(host=HOST, port=8001))
    saved = _split(80) if configured else None
    assert asyncio.run(_post(manager, "n", _split(58))) == 200
    _assert_route(manager, capsys, "n", saved, _split(58))
    asyncio.run(manager.apply(config))
    _assert_route(manager, capsys, "n", saved, saved)


@pytest.mark.parametrize("before_attach", [False, True])
def test_slot_and_routing_preserve_each_other(manager, transport, capsys, before_attach):
    _up(manager, {"n": 80}, two=True)
    owner_modules = _modules()
    attached = []

    def change_route():
        with patch.dict(sys.modules, owner_modules), patch("os.getpid", return_value=transport.pid):
            manager.set_routing("n", _split(12))

    async def start(*args, **kwargs):
        # The caller already read state, but hasn't published the service yet.
        if before_attach:
            change_route()
        return MagicMock(pid=42)

    async def while_attached():
        if not before_attach:
            change_route()
        assert manager.adapters["m"].backend == BackendTarget(host=HOST, port=38002)
        attached.append(load_state(manager.project_dir))

    async def slot():
        with _separate_caller() as caller:
            from baton.process import ProcessManager

            sock = MagicMock()
            sock.socket.return_value.__enter__.return_value.getsockname.return_value = (HOST, 38002)
            args = argparse.Namespace(
                dir=str(manager.project_dir), node="m", service_cmd="demo-service",
                mock=False, remote=None, skip_validate=True,
            )
            with (
                patch.object(caller, "socket", sock),
                patch.object(ProcessManager, "start", start),
                patch.object(ProcessManager, "stop", AsyncMock()),
                patch.object(asyncio, "sleep", AsyncMock()),
                patch.object(asyncio.get_running_loop(), "add_signal_handler"),
                patch.object(asyncio.Event, "wait", AsyncMock(side_effect=while_attached)),
            ):
                return await caller._cmd_slot(args)

    assert asyncio.run(slot()) == 0
    assert len(attached) == 1
    state = attached[0]
    assert state.adapters["n"].routing_config == _split(12).model_dump()
    assert state.live_nodes == ["m"]
    assert state.collapse_level == CollapseLevel.PARTIAL
    active = state.adapters["m"]
    assert active.status == NodeStatus.ACTIVE
    assert not active.service.is_mock
    assert active.service.command == "demo-service"
    assert active.service.pid == 42
    detached = load_state(manager.project_dir)
    assert detached.live_nodes == []
    assert detached.collapse_level == CollapseLevel.FULL_MOCK
    assert detached.adapters["m"].status == NodeStatus.LISTENING
    assert detached.adapters["m"].service.is_mock
    _assert_route(manager, capsys, "n", _split(12), _split(12))


@pytest.mark.parametrize("startup", ["up", "apply"])
@pytest.mark.parametrize("port", [17002, management_port_for(17002)])
def test_incomplete_boot_releases_listeners(manager, transport, capsys, port, startup):
    _write_config(manager, {"m": 80}, two=True)
    config = load_circuit_config(manager.project_dir)
    transport.conflict = (HOST, port)
    with pytest.raises(OSError):
        asyncio.run(manager.up() if startup == "up" else manager.apply(config))
    assert (HOST, 17001) in transport.starts
    assert (HOST, management_port_for(17001)) in transport.starts
    assert not transport.listeners
    assert not manager.adapters
    assert not manager._controls
    assert manager.state is None or not manager.state.adapters
    state = load_state(manager.project_dir)
    assert state is None or not state.adapters

    transport.conflict = None
    _assert_retry(manager, config, capsys)


def test_retry_after_manual_listener_cleanup(manager, transport, capsys):
    _write_config(manager, {"m": 80}, two=True)
    config = load_circuit_config(manager.project_dir)
    transport.conflict = (HOST, 17002)
    with pytest.raises(OSError):
        asyncio.run(manager.apply(config))
    for listener in [*manager._controls.values(), *manager.adapters.values()]:
        asyncio.run(listener.stop())
    transport.conflict = None
    _assert_retry(manager, config, capsys)


def _assert_retry(manager, config, capsys):
    state = asyncio.run(manager.apply(config))
    assert set(state.adapters) == set(manager.adapters) == set(manager._controls) == {"n", "m"}
    assert set(load_state(manager.project_dir).adapters) == {"n", "m"}
    for name in ("n", "m"):
        assert manager.adapters[name].is_running
        assert manager._controls[name].is_running
        node = manager.adapters[name].node
        status, _ = asyncio.run(cli._control_get(node.host, node.management_port, "/routing"))
        assert status == 200
    _assert_route(manager, capsys, "m", _split(80), _split(80))


def test_apply_checks_all_live_locks_first(manager, capsys):
    config = _up(manager, {"n": 80, "m": 80}, two=True)
    before = load_state(manager.project_dir)
    assert asyncio.run(_post(manager, "n", _split(6))) == 200
    assert asyncio.run(_post(manager, "m", _split(6, locked=True))) == 200
    first = manager.adapters["n"]
    with patch.object(first, "set_routing", wraps=first.set_routing) as update:
        with pytest.raises((RuntimeError, ValueError), match="(?i)lock"):
            asyncio.run(manager.apply(config))
        update.assert_not_called()
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", _split(80), _split(6))
    _assert_route(manager, capsys, "m", _split(80), _split(6, locked=True))

    assert _run(manager, ["route", "unlock", "m"], separate=True) == 0
    asyncio.run(manager.apply(config))
    for name in ("n", "m"):
        _assert_route(manager, capsys, name, _split(80), _split(80))


def test_apply_rejects_unknown_routing_node_before_updates(manager, capsys):
    _up(manager, {"n": 80})
    before = load_state(manager.project_dir)
    _write_config(manager, {"n": 12, "unknown": 80})
    first = manager.adapters["n"]
    with patch.object(first, "set_routing", wraps=first.set_routing) as update:
        assert _run(manager, ["apply"]) != 0
        update.assert_not_called()
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", _split(80), _split(80))


def test_separate_lock_and_unlock(manager, transport, capsys):
    _up(manager, {"n": 80})
    starts = transport.starts.copy()
    assert _run(manager, ["route", "lock", "n"], separate=True) == 0
    locked = _split(80, locked=True)
    _assert_route(manager, capsys, "n", locked, locked)
    assert asyncio.run(_post(manager, "n", _split(12))) == 423
    assert _run(manager, ["route", "unlock", "n"], separate=True) == 0
    _assert_route(manager, capsys, "n", _split(80), _split(80))
    assert transport.starts == starts


@pytest.mark.parametrize("action", ["lock", "unlock"])
def test_lock_requires_route(manager, capsys, action):
    _up(manager, {})
    manager.adapters["n"].set_backend(BackendTarget(host=HOST, port=8001))
    before = load_state(manager.project_dir)
    assert _run(manager, ["route", action, "n"]) != 0
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", None, None)


@pytest.mark.parametrize("action", ["set", "clear", "post"])
def test_locked_route_rejects_change(manager, capsys, action):
    _up(manager, {"n": 80})
    manager.lock_routing("n")
    before = load_state(manager.project_dir)
    if action == "post":
        assert asyncio.run(_post(manager, "n", _split(12))) == 423
    else:
        args = _set() if action == "set" else ["route", "clear", "n"]
        assert _run(manager, args) != 0
    assert load_state(manager.project_dir) == before
    locked = _split(80, locked=True)
    _assert_route(manager, capsys, "n", locked, locked)


INVALID = {
    "negative": (-1, 100),
    "over": (101, 0),
    "total": (60, 30),
    "truncated": (12, 88),
}


async def _post_raw(node, body):
    reader, writer = await asyncio.open_connection(node.host, node.management_port)
    try:
        writer.write(
            f"POST /routing HTTP/1.1\r\n"
            f"Host: {node.host}:{node.management_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        )
        await writer.drain()
        return int((await reader.readline()).split()[1])
    finally:
        writer.close()


def _invalid(manager, action, live):
    a, b = INVALID[action]
    if live:
        data = _split(12).model_dump(mode="json")
        data["targets"][0]["weight"] = a
        data["targets"][1]["weight"] = b
        body = json.dumps(data).encode()
        if action == "truncated":
            body = body[:-1]
        assert asyncio.run(_post_raw(manager.adapters["n"].node, body)) == 400
    else:
        args = _set()
        args[-1] = f"a:8001:{a},b:8002:{b}" if action != "truncated" else "a:8001:12,b:8002:"
        assert _run(manager, args) != 0


@pytest.mark.parametrize("action", INVALID)
@pytest.mark.parametrize("live", [False, True])
def test_malformed_split(manager, capsys, action, live):
    _up(manager, {"n": 80})
    before = load_state(manager.project_dir)
    _invalid(manager, action, live)
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", _split(80), _split(80))


async def _paired(manager, pct):
    # Submit two different splits together. The final route must be the last
    # successful write, regardless of which request reaches the handler first.
    completed = []

    async def submit(weight):
        status = await _post(manager, "n", _split(weight))
        completed.append(weight)
        return status

    statuses = await asyncio.gather(submit(37), submit(pct))
    return statuses, completed[-1]


@pytest.mark.parametrize("seed", range(10))
def test_routing_sequence(manager, capsys, seed):
    rng = random.Random(seed)
    config = _up(manager, {"n": 80})
    manager.adapters["n"].set_backend(BackendTarget(host=HOST, port=8001))
    # Model the split and lock independently of the adapter and state models.
    saved = live = 80
    locked = False
    # Always exercise the boundaries, replay and rejection paths before the random tail.
    actions = [
        ("set", 0), ("set", 0), ("post", 100), ("paired", 6), ("apply", 80),
        ("set", 100), ("lock", 0), ("clear", 0), ("set", 12), ("post", 12),
        ("show", 0), ("unlock", 0), ("clear", 0), ("post", 58), ("apply", 80),
        *((action, 0) for action in INVALID),
    ]
    choices = ["set", "post", "paired", "lock", "unlock", "apply", "show", "clear", *INVALID]
    while len(actions) < 50:
        actions.append((rng.choice(choices), rng.randint(0, 100)))

    for step, (action, pct) in enumerate(actions):
        context = seed, step, action, pct
        before = load_state(manager.project_dir)
        unchanged = action in INVALID or action in ("post", "paired", "show")
        if action in INVALID:
            _invalid(manager, action, live=bool(rng.getrandbits(1)))
        elif action in ("post", "paired"):
            status = 423 if locked else 200
            if action == "paired":
                statuses, pct = asyncio.run(_paired(manager, pct))
                assert statuses == [status, status], context
            else:
                assert asyncio.run(_post(manager, "n", _split(pct))) == status, context
            if not locked:
                live = pct
        elif action == "apply":
            if locked:
                unchanged = True
                with pytest.raises((ValueError, RuntimeError), match="(?i)lock"):
                    asyncio.run(manager.apply(config))
            else:
                asyncio.run(manager.apply(config))
                saved = live = 80
        elif action != "show":
            args = _set(pct=pct) if action == "set" else ["route", action, "n"]
            rejected = locked if action in ("set", "clear") else live is None
            unchanged = rejected
            assert (_run(manager, args) != 0) == rejected, context
            if not rejected:
                if action == "set":
                    saved = live = pct
                elif action == "clear":
                    saved = live = None
                else:
                    saved = live
                    locked = action == "lock"
        if unchanged:
            assert load_state(manager.project_dir) == before, context
        if locked:
            assert asyncio.run(_post(manager, "n", _split(42))) == 423, context
        _assert_route(
            manager, capsys, "n",
            None if saved is None else _split(saved, locked),
            None if live is None else _split(live, locked),
        )


@pytest.mark.parametrize("security", [
    {"control": {"auth": True, "token_env": TOKEN_ENV}},
    {"tls": {"mode": "full", "cert": "demo.pem", "key": "demo.key"}},
])
def test_live_apply_rejects_security_edits_before_routing(manager, capsys, security):
    _up(manager, {"n": 80})
    before = load_state(manager.project_dir)
    _write_config(manager, {"n": 12})
    path = manager.project_dir / CONFIG_FILENAME
    data = yaml.safe_load(path.read_text())
    data["security"] = security
    path.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="(?i)restart"):
        asyncio.run(manager.apply(load_circuit_config(manager.project_dir)))
    assert _run(manager, ["apply", "--dry-run"], separate=True) == 0
    assert "restart" in capsys.readouterr().out.lower()
    assert _run(manager, ["apply"], separate=True) != 0
    assert load_state(manager.project_dir) == before
    _assert_route(manager, capsys, "n", _split(80), _split(80))


@pytest.mark.parametrize("listener", ["data", "control"])
def test_apply_requires_every_listener(manager, listener):
    _up(manager, {"n": 80}, two=True)
    before = load_state(manager.project_dir)
    stopped = manager.adapters["m"] if listener == "data" else manager._controls["m"]
    stopped._server.close()
    assert not stopped.is_running
    _write_config(manager, {"n": 12}, two=True)
    assert _run(manager, ["apply"], separate=True) != 0
    assert manager.adapters["n"].routing == _split(80)
    assert load_state(manager.project_dir) == before


def test_preview_requires_manual_restart_for_running_port_change(manager, capsys):
    _up(manager, {"n": 80})
    before = load_state(manager.project_dir)
    _write_config(manager, {"n": 12}, port=17003)
    assert _run(manager, ["apply", "--dry-run"], separate=True) == 0
    plan = capsys.readouterr().out.lower()
    assert "manual restart" in plan
    assert "will tear down" not in plan
    assert _run(manager, ["apply"], separate=True) != 0
    assert load_state(manager.project_dir) == before


@pytest.mark.parametrize("separate", [False, True])
def test_metadata_keeps_slotted_service_and_bound_adapter(manager, transport, separate):
    _up(manager, {}, host=BOUND)
    with (
        patch.object(manager._process_mgr, "start", AsyncMock(return_value=MagicMock(pid=42))),
        patch.object(asyncio, "sleep", AsyncMock()),
    ):
        asyncio.run(manager.slot("n", "demo-service"))
    adapter = manager.adapters["n"]
    backend = adapter.backend
    starts = transport.starts.copy()
    before = load_state(manager.project_dir)
    path = manager.project_dir / CONFIG_FILENAME
    data = yaml.safe_load(path.read_text())
    data["nodes"][0]["metadata"] = {"team": "demo"}
    path.write_text(yaml.safe_dump(data))

    with patch.object(manager._process_mgr, "stop_all", AsyncMock()) as stop:
        if separate:
            assert _run(manager, ["apply"], separate=True) == 0
        else:
            asyncio.run(manager.apply(load_circuit_config(manager.project_dir)))
        stop.assert_not_awaited()
    assert manager.adapters["n"] is adapter
    assert adapter.node.host == BOUND
    assert adapter.node.metadata == {"team": "demo"}
    assert adapter._protocol_ctx.node == adapter.node
    assert adapter.backend == backend
    assert transport.starts == starts
    assert load_circuit_spec(manager.project_dir).nodes[0].metadata == {"team": "demo"}
    after = load_state(manager.project_dir)
    assert after.owner_id == before.owner_id
    assert after.live_nodes == ["n"]
    assert after.adapters["n"].service == before.adapters["n"].service


def test_control_tls_uses_dns_identity_at_bound_ip(manager, transport):
    _write_config(manager, {})
    path = manager.project_dir / CONFIG_FILENAME
    data = yaml.safe_load(path.read_text())
    data["nodes"][0]["host"] = "node.example.test"
    cert = manager.project_dir / "demo.pem"
    key = manager.project_dir / "demo.key"
    cert.touch()
    key.touch()
    data["security"] = {"tls": {"mode": "full", "cert": str(cert), "key": str(key)}}
    path.write_text(yaml.safe_dump(data))

    with patch.object(ssl.SSLContext, "load_cert_chain"):
        asyncio.run(manager.up(adapter_host=BOUND))
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with (
        patch("ssl.create_default_context", return_value=client) as context,
        patch.object(asyncio, "open_connection", wraps=transport.connect) as connect,
    ):
        assert _run(manager, _set(), separate=True) == 0
    context.assert_called_once_with(cafile=str(cert))
    connect.assert_awaited_once_with(
        BOUND, management_port_for(17001), ssl=client, server_hostname="node.example.test",
    )
    assert client.check_hostname
    assert client.verify_mode == ssl.CERT_REQUIRED


async def _serve_until_check(manager, command, check):
    args = argparse.Namespace(
        dir=str(manager.project_dir), adapter_host=HOST, mock_host=HOST, mock=True, services=False,
    )
    with (
        patch("baton.lifecycle.LifecycleManager", return_value=manager),
        patch.object(asyncio.get_running_loop(), "add_signal_handler"),
        patch.object(asyncio.Event, "wait", AsyncMock(side_effect=check)) as wait,
    ):
        result = await command(args)
        wait.assert_awaited_once()
        return result


@pytest.mark.parametrize("command", [cli._cmd_up, cli._cmd_apply])
def test_mock_status_survives_route_commit(manager, transport, command):
    _write_config(manager, {}, two=True)

    async def check():
        assert load_state(manager.project_dir).adapters["m"].status == NodeStatus.ACTIVE
        manager.set_routing("n", _split(12))
        assert manager.state.adapters["m"].status == NodeStatus.ACTIVE
        assert load_state(manager.project_dir).adapters["m"].status == NodeStatus.ACTIVE
        assert (HOST, manager.adapters["m"].backend.port) in transport.listeners

    assert asyncio.run(_serve_until_check(manager, command, check)) == 0
    assert not transport.listeners


def test_locked_apply_has_mock_after_unlock_and_clear(manager, transport):
    _write_config(manager, {"n": 80})
    path = manager.project_dir / CONFIG_FILENAME
    data = yaml.safe_load(path.read_text())
    data["routing"]["n"]["locked"] = True
    path.write_text(yaml.safe_dump(data))

    async def check():
        adapter = manager.adapters["n"]
        assert adapter.routing == _split(80, locked=True)
        manager.unlock_routing("n")
        manager.clear_routing("n")
        target = adapter._select_backend()
        assert target == BackendTarget(host=HOST, port=service_port_for(17001))
        assert (target.host, target.port) in transport.listeners

    assert asyncio.run(_serve_until_check(manager, cli._cmd_apply, check)) == 0


def test_unslot_uses_running_mock_after_pending_edit(manager, transport):
    _write_config(manager, {})

    async def check():
        adapter = manager.adapters["n"]
        adapter.set_backend(BackendTarget(host=HOST, port=8001))
        _write_config(manager, {}, port=17003)
        with _separate_caller() as caller:
            args = argparse.Namespace(dir=str(manager.project_dir), node="n", remote=None)
            assert await caller._cmd_unslot(args) == 0
        target = adapter._select_backend()
        assert target == BackendTarget(host=HOST, port=service_port_for(17001))
        assert (target.host, target.port) in transport.listeners

    assert asyncio.run(_serve_until_check(manager, cli._cmd_up, check)) == 0


def test_mock_bind_failure_never_publishes_owner(manager, transport):
    from baton.lifecycle import local_owner

    _write_config(manager, {"n": 80}, two=True)
    transport.conflict = (HOST, service_port_for(17002))
    observed = []

    async def bind(handler, host, port, **kwargs):
        if (host, port) == transport.conflict:
            observed.append((local_owner(manager.project_dir), load_state(manager.project_dir)))
        return await transport.start(handler, host, port, **kwargs)

    with patch.object(asyncio, "start_server", bind):
        assert _run(manager, ["apply"]) != 0
    assert observed == [(None, None)]
    assert not transport.listeners
    assert local_owner(manager.project_dir) is None
    assert load_state(manager.project_dir) is None


def test_up_uses_one_snapshot_across_mock_bind(manager, transport):
    _write_config(manager, {})

    async def bind(handler, host, port, **kwargs):
        if port == service_port_for(17001):
            _write_config(manager, {}, port=17003)
        return await transport.start(handler, host, port, **kwargs)

    async def check():
        assert load_circuit_config(manager.project_dir).nodes[0].port == 17003
        assert load_circuit_spec(manager.project_dir).nodes[0].port == 17001
        adapter = manager.adapters["n"]
        assert adapter.node.port == 17001
        assert adapter.backend.port == service_port_for(17001)
        assert (HOST, adapter.backend.port) in transport.listeners

    with patch.object(asyncio, "start_server", bind):
        assert asyncio.run(_serve_until_check(manager, cli._cmd_up, check)) == 0
