"""Offline export and reapplication of unchanged running circuits."""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import yaml

from baton import cli, lifecycle
from baton.audit_sidecar import AuditSidecar
from baton.config import CONFIG_FILENAME, load_circuit_config
from baton.lifecycle import LifecycleManager, _compute_convergence_actions
from baton.routing import ab_split, header_route
from baton.state import BATON_DIR, CIRCUIT_FILE, STATE_FILE, load_circuit_spec, load_state
from baton.tracing import NullExporter

EXPORTS = ("stdout", "file", "in_place")
ACTIONS = (*EXPORTS, "preview", "apply", "twice", "fresh", "show",
           "missing", "bad_port", "interrupt", "parallel")
WEIGHTS = (12, 12, 6, 10, 12, 7, 10, 6, 5, 5, 7, 8)


def _run_now(coro):
    """Drive synchronous offline operations without opening event loop sockets."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    finally:
        coro.close()
    raise AssertionError("Unexpected asynchronous wait")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def start(self):
        """Leave listeners unbound."""

    for server in (lifecycle.Adapter, lifecycle.AdapterControlServer, AuditSidecar):
        monkeypatch.setattr(server, "start", start)
    monkeypatch.setattr(lifecycle, "create_span_exporter", lambda *a, **kw: NullExporter())
    monkeypatch.setattr(cli.asyncio, "run", _run_now)


def _start(directory, seed):
    node = {"name": "n", "port": 8001}
    data = {"name": "grid", "nodes": [node]}
    variant = seed % 8
    if variant == 1:
        node["management_port"] = 9999
    elif variant == 2:
        node["telemetry"] = {"classes": [{"match": "GET /p", "class": "read"}]}
    elif variant == 3:
        data["observability"] = {"otlp_enabled": False}
    elif variant == 4:
        data["audit_channel"] = {"port": 9123}
    elif variant == 5:
        data["nodes"].append({"name": "m", "port": 8002, "proxy_mode": "tcp"})
        data["edges"] = [{"source": "n", "target": "m", "policy": {"retries": 2}}]

    (directory / CONFIG_FILENAME).write_text(yaml.safe_dump(data))
    config = load_circuit_config(directory)
    manager = LifecycleManager(directory)
    _run_now(manager.apply(config))
    if variant in (6, 7):
        if variant == 6:
            route = ab_split("127.0.0.1", 8101, 8102, pct_a=seed % 101)
            manager.set_routing("n", route)
            manager.lock_routing("n")
            route = route.model_copy(update={"locked": True})
        else:
            route = header_route(
                [("a", "127.0.0.1", 8101), ("b", "127.0.0.1", 8102)],
                "X-Group", [("2", "b")], "a",
            )
            manager.set_routing("n", route)
        config = config.model_copy(update={"routing": {"n": route}})
    return manager, config


def _command(directory, capsys, *args, expected=0):
    capsys.readouterr()
    result = cli.main([*args, "--dir", str(directory)])
    captured = capsys.readouterr()
    assert result == expected, (args, captured.err)
    return captured.out


def _export(directory, capsys, action):
    path = directory / CONFIG_FILENAME
    before = path.read_bytes()
    if action == "stdout":
        output = _command(directory, capsys, "export")
        assert path.read_bytes() == before
        path.write_text(output)
    else:
        target = directory / "copy.yaml" if action == "file" else path
        _command(directory, capsys, "export", "--output", str(target))
        if action == "file":
            assert path.read_bytes() == before
            target.replace(path)


def _plan(directory):
    config = load_circuit_config(directory)
    return _compute_convergence_actions(
        config, config.to_circuit_spec(), load_state(directory), load_circuit_spec(directory),
    )


def _fresh_plan(directory):
    """Stop the real CLI after planning, before executing any action."""
    class Planned(Exception):
        pass

    def observe(*args, **kwargs):
        raise Planned(_compute_convergence_actions(*args, **kwargs))

    with patch.object(lifecycle, "_compute_convergence_actions", observe):
        with pytest.raises(Planned) as result:
            cli.main(["apply", "--dir", str(directory)])
    return result.value.args[0]


def _invalid(directory, capsys, action):
    path = directory / CONFIG_FILENAME
    if action == "missing":
        _command(directory / "absent", capsys, "export", "--output", str(path), expected=1)
    elif action == "bad_port":
        bad = directory / "invalid"
        bad.mkdir(exist_ok=True)
        invalid = bad / CONFIG_FILENAME
        invalid.write_text("nodes: [{name: n, port: 65536}]\n")
        before = invalid.read_bytes()
        _command(bad, capsys, "apply", "--dry-run", expected=1)
        assert invalid.read_bytes() == before
    else:
        assert action == "interrupt"
        with patch.object(cli, "load_state", side_effect=KeyboardInterrupt):
            _command(directory, capsys, "export", "--output", str(path), expected=130)


@pytest.mark.parametrize("action", ["missing", "bad_port", "interrupt"])
def test_failed_operation_preserves_project(project_dir, capsys, action):
    _start(project_dir, 6)
    before = {p: p.read_bytes() for p in project_dir.rglob("*") if p.is_file()}
    _invalid(project_dir, capsys, action)
    for path, content in before.items():
        assert path.read_bytes() == content


@pytest.mark.parametrize("seed", [1, 2, 3, 4], ids=["management", "telemetry", "otlp", "audit"])
def test_export_preserves_settings(project_dir, capsys, seed):
    _, expected = _start(project_dir, seed)
    _export(project_dir, capsys, "stdout")
    assert load_circuit_config(project_dir) == expected


def test_fresh_apply_agrees_with_preview(project_dir, capsys):
    _start(project_dir, 0)
    _export(project_dir, capsys, "in_place")
    assert "No changes needed" in _command(project_dir, capsys, "apply", "--dry-run")
    assert _fresh_plan(project_dir) == []


def test_reapply_preserves_explicit_management_port(project_dir, capsys):
    manager, expected = _start(project_dir, 1)
    adapter = manager.adapters["n"]
    _export(project_dir, capsys, "file")
    for _ in range(2):
        _run_now(manager.apply(load_circuit_config(project_dir)))
        assert manager.adapters["n"] is adapter
        assert load_circuit_spec(project_dir) == expected.to_circuit_spec()
        assert adapter.node.management_port == 9999


def _exercise(directory, capsys, manager, action, pool):
    path = directory / CONFIG_FILENAME
    before = path.read_bytes()
    state = directory / BATON_DIR / STATE_FILE
    circuit = directory / BATON_DIR / CIRCUIT_FILE
    saved = state.read_bytes(), circuit.read_bytes()
    if action in EXPORTS:
        _export(directory, capsys, action)
    elif action in ("preview", "fresh"):
        assert "No changes needed" in _command(directory, capsys, "apply", "--dry-run")
        if action == "fresh":
            assert _fresh_plan(directory) == []
    elif action in ("apply", "twice"):
        for _ in range(2 if action == "twice" else 1):
            assert _plan(directory) == []
            assert _run_now(manager.apply(load_circuit_config(directory))) is manager.state
    elif action == "show":
        output = _command(directory, capsys, "route", "show", "n")
        route = load_state(directory).adapters["n"].routing_config
        if route is None:
            assert "single backend" in output
        else:
            assert json.loads(output) == route
    elif action == "parallel":
        assert list(pool.map(_plan, [directory, directory])) == [[], []]
    else:
        _invalid(directory, capsys, action)

    if action not in EXPORTS:
        assert path.read_bytes() == before
    if action not in ("apply", "twice"):
        assert (state.read_bytes(), circuit.read_bytes()) == saved


def test_export_reapply_sequences(project_dir, capsys):
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for seed in range(10):
            directory = project_dir / str(seed)
            directory.mkdir()
            manager, expected = _start(directory, seed)
            adapters = dict(manager.adapters)
            original = load_state(directory).model_dump(exclude={"updated_at"})
            rng = random.Random(seed)
            actions = rng.choices(EXPORTS, WEIGHTS[:3]) + rng.choices(ACTIONS, WEIGHTS, k=49)
            for step, action in enumerate(actions, 1):
                _exercise(directory, capsys, manager, action, pool)
                context = seed, step, action
                assert load_circuit_config(directory) == expected, context
                assert load_circuit_spec(directory) == expected.to_circuit_spec(), context
                state = load_state(directory)
                assert state.model_dump(exclude={"updated_at"}) == original, context
                assert manager.state == state, context
                assert manager.adapters.keys() == adapters.keys(), context
                assert manager._audit_sidecar.port == expected.audit_channel.port, context
                for node in expected.nodes:
                    adapter = adapters[node.name]
                    assert manager.adapters[node.name] is adapter, context
                    assert adapter.node == node, context
                    assert adapter.routing == expected.routing.get(node.name), context
                    telemetry = expected.node_telemetry.get(node.name)
                    assert adapter._telemetry_rules == (telemetry.classes if telemetry else [])
                assert _plan(directory) == [], context
    assert time.monotonic() - started < 30


def test_fresh_apply_exits_without_startup_or_wait(project_dir, capsys):
    _start(project_dir, 0)
    _export(project_dir, capsys, "in_place")
    with (
        patch.object(lifecycle.Adapter, "start") as start,
        patch("baton.collapse.build_mock_server") as build,
        patch.object(cli.asyncio, "get_running_loop") as loop,
    ):
        assert "No changes needed" in _command(project_dir, capsys, "apply")
        start.assert_not_called()
        build.assert_not_called()
        loop.assert_not_called()


def test_dead_owner_requires_boot(project_dir, capsys):
    _start(project_dir, 0)
    with patch("os.kill", side_effect=ProcessLookupError):
        assert "BOOT" in _command(project_dir, capsys, "apply", "--dry-run")
        fresh = LifecycleManager(project_dir)
        _run_now(fresh.apply(load_circuit_config(project_dir)))
        assert "n" in fresh.adapters


@pytest.mark.parametrize("change", ["audit", "telemetry", "otlp", "adapter_host", "mock_host"])
def test_runtime_change_requires_boot(project_dir, capsys, change):
    _start(project_dir, 0)
    path = project_dir / CONFIG_FILENAME
    data = yaml.safe_load(path.read_text())
    args = []
    hosts = {}
    if change == "audit":
        data["audit_channel"] = {"port": 9123}
    elif change == "telemetry":
        data["nodes"][0]["telemetry"] = {"classes": [{"match": "GET /p", "class": "read"}]}
    elif change == "otlp":
        data["observability"] = {"otlp_enabled": False}
    else:
        args = ["--" + change.replace("_", "-"), "0.0.0.0"]
        hosts[change] = "0.0.0.0"
    path.write_text(yaml.safe_dump(data))
    assert "BOOT" in _command(project_dir, capsys, "apply", "--dry-run", *args)
    fresh = LifecycleManager(project_dir)
    _run_now(fresh.apply(load_circuit_config(project_dir), **hosts))
    assert "n" in fresh.adapters
    assert "No changes needed" in _command(project_dir, capsys, "apply", *args)


def test_interrupted_in_place_write_preserves_yaml(project_dir, capsys):
    _start(project_dir, 6)
    path = project_dir / CONFIG_FILENAME
    before = path.read_bytes()

    def interrupt(data, stream, **kwargs):
        stream.write("name: partial")
        stream.flush()
        raise KeyboardInterrupt

    with patch.object(yaml, "dump", interrupt):
        _command(project_dir, capsys, "export", "--output", str(path), expected=130)
    assert path.read_bytes() == before


def test_interrupted_mock_start_requires_retry(project_dir, capsys):
    (project_dir / CONFIG_FILENAME).write_text("nodes: [{name: n, port: 8001}]\n")
    args = ["apply", "--dir", str(project_dir)]
    starts = []
    overlapping = []

    async def interrupt(self, host):
        starts.append(host)
        if len(starts) == 1:
            _export(project_dir, capsys, "in_place")
            overlapping.append(cli.main(args))
        raise KeyboardInterrupt

    with patch("baton.mock.MockServer.start", interrupt):
        initial = cli.main(args)
        retry = cli.main(args)
    assert (initial, overlapping, retry) == (130, [130], 130)
    assert len(starts) == 3


def test_completed_mock_start_allows_reuse(project_dir, capsys):
    (project_dir / CONFIG_FILENAME).write_text("nodes: [{name: n, port: 8001}]\n")

    async def reapply():
        _export(project_dir, capsys, "in_place")
        assert "No changes needed" in _command(project_dir, capsys, "apply")

    with (
        patch("baton.mock.MockServer.start") as start,
        patch("baton.mock.MockServer.stop"),
        patch.object(LifecycleManager, "down"),
        patch.object(cli.asyncio, "get_running_loop"),
        patch.object(cli.asyncio.Event, "wait", side_effect=reapply) as wait,
    ):
        _command(project_dir, capsys, "apply")
        wait.assert_awaited_once()
        start.assert_awaited_once()


@pytest.mark.parametrize("setting", ["disabled", "enabled", "empty_classes"])
def test_export_preserves_explicit_defaults(project_dir, capsys, setting):
    node = {"name": "n", "port": 8001}
    data = {"nodes": [node]}
    if setting == "empty_classes":
        node["telemetry"] = {"classes": []}
    else:
        data["observability"] = {
            "otlp_enabled": setting == "enabled",
            "otlp_endpoints": [{"endpoint": "localhost:4317"}],
        }
    (project_dir / CONFIG_FILENAME).write_text(yaml.safe_dump(data))
    config = load_circuit_config(project_dir)
    _run_now(LifecycleManager(project_dir).apply(config))
    _export(project_dir, capsys, "in_place")
    assert load_circuit_config(project_dir) == config
    assert "No changes needed" in _command(project_dir, capsys, "apply", "--dry-run")
    with patch.object(lifecycle.Adapter, "start") as start:
        assert "No changes needed" in _command(project_dir, capsys, "apply")
        start.assert_not_called()


def test_interrupted_mock_start_preserves_project(project_dir, capsys):
    _start(project_dir, 6)
    (project_dir / CONFIG_FILENAME).write_text("nodes: [{name: m, port: 8002}]\n")
    before = {p: p.read_bytes() for p in project_dir.rglob("*") if p.is_file()}
    with patch("baton.mock.MockServer.start", side_effect=KeyboardInterrupt):
        _command(project_dir, capsys, "apply", expected=130)
    for path, content in before.items():
        assert path.read_bytes() == content


def test_teardown_requires_boot(project_dir, capsys):
    manager, _ = _start(project_dir, 0)
    assert "No changes needed" in _command(project_dir, capsys, "apply", "--dry-run")

    async def stopping():
        assert "BOOT" in _command(project_dir, capsys, "apply", "--dry-run")
        fresh = LifecycleManager(project_dir)
        await fresh.apply(load_circuit_config(project_dir))
        assert "n" in fresh.adapters

    with (
        patch.object(lifecycle.AdapterControlServer, "stop"),
        patch.object(lifecycle.Adapter, "drain"),
        patch.object(lifecycle.Adapter, "stop", side_effect=stopping) as stop,
    ):
        _run_now(manager.down())
        stop.assert_awaited_once()
