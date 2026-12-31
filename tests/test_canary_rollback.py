"""Canary decisions across routing edits and adapter replacement."""

import asyncio
import json
import random
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from baton.adapter import Adapter, AdapterMetrics
from baton.adapter_control import AdapterControlServer
from baton.canary import CanaryController
from baton.dora import EVENTS_FILE, EventType
from baton.lifecycle import LifecycleManager
from baton.schemas import (
    CircuitConfig,
    NodeSpec,
    RoutingConfig,
    RoutingRule,
    RoutingStrategy,
    RoutingTarget,
)
from baton.state import BATON_DIR, STATE_FILE, load_state, read_jsonl


HOST = "127.0.0.1"
PROMOTE = EventType.CANARY_PROMOTE
FAILURE = EventType.FAILURE_DETECTED
ROLLBACK = EventType.CANARY_ROLLBACK


def _run_async(test):
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return run


def _route(label="stable", pct=10, extra=None):
    weight = extra.weight if extra else 0
    targets = [
        RoutingTarget(name=label, host=HOST, port=39500, weight=100 - pct - weight),
        RoutingTarget(name="canary", host=HOST, port=39501, weight=pct),
    ]
    if extra:
        targets.append(extra)
    return RoutingConfig(strategy=RoutingStrategy.CANARY, targets=targets)


STANDBY = RoutingTarget(name="standby", port=39502, weight=0)


def _config(route, other_port=19600):
    return CircuitConfig(
        nodes=[
            NodeSpec(name="api", port=19500),
            NodeSpec(name="other", port=other_port),
        ],
        routing={"api": route} if route else {},
    )


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr("baton.audit_sidecar.AuditSidecar.start", AsyncMock())
    monkeypatch.setattr(Adapter, "start", AsyncMock())
    monkeypatch.setattr(AdapterControlServer, "start", AsyncMock())
    monkeypatch.setattr("baton.lifecycle.create_span_exporter", Mock(return_value=None))


@pytest.fixture
def start(project_dir, offline):
    async def boot(route=None, directory="run"):
        mgr = LifecycleManager(project_dir / directory)
        await mgr.apply(_config(route or _route()))
        controller = CanaryController(
            mgr.adapters["api"], "api", mgr, project_dir=mgr.project_dir,
        )
        return mgr, controller

    return boot


def _samples(adapter, latencies, target="canary", errors=0):
    metrics = adapter._target_metrics.setdefault(target, AdapterMetrics())
    for index, latency in enumerate(latencies):
        metrics.requests_total += 1
        metrics.record_status(503 if index < errors else 200)
        metrics.record_latency(latency)


def _draws(adapter):
    endpoints = []
    with patch("baton.adapter.random.randint", side_effect=range(1, 101)) as draw:
        for _ in range(100):
            backend = adapter._select_backend()
            endpoints.append((backend.host, backend.port))
        assert draw.call_count == 100
    return endpoints


def _check(mgr, controller, route, events, outcome=""):
    assert controller.outcome == outcome
    live = mgr.adapters["api"].routing
    if outcome == "rolled_back" and ROLLBACK in events:
        # Only the assignments matter once one endpoint gets every draw.
        assert live.strategy == route.strategy
        assert not live.locked
        assert sorted(live.targets, key=lambda t: t.port) == route.targets
    else:
        assert live == route
    saved = load_state(mgr.project_dir).adapters["api"].routing_config
    assert saved == (live.model_dump() if live else None)
    records = read_jsonl(mgr.project_dir, EVENTS_FILE)
    assert [(e["node_name"], e["type"]) for e in records] == [
        ("api", event) for event in events
    ]
    if outcome:
        assert not controller.is_running
        assert _draws(mgr.adapters["api"]) == [
            (t.host, t.port) for t in route.targets for _ in range(t.weight)
        ]


def _rolled_back(mgr, controller, label="base", prior=()):
    _check(mgr, controller, _route(label, 0), [*prior, FAILURE, ROLLBACK], "rolled_back")


@asynccontextmanager
async def _timers(controller, count=1):
    """Park run loops at their real sleep boundary and release one round at a time."""
    yield_loop = asyncio.sleep
    waiting = []

    async def park(delay):
        gate = asyncio.get_running_loop().create_future()
        waiting.append(gate)
        await gate

    async def release():
        assert len(waiting) == count
        for gate in waiting:
            gate.set_result(None)
        waiting.clear()
        await yield_loop(0)
        for task in tasks:
            if task.done():
                task.result()

    with patch("baton.canary.asyncio.sleep", park):
        tasks = [asyncio.create_task(controller.run()) for _ in range(count)]
        try:
            await yield_loop(0)
            assert controller.is_running
            yield release
        finally:
            controller.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("latency, errors", [(600, 0), (100, 2)])
@_run_async
async def test_seed_3_rename_then_failure(start, latency, errors):
    mgr, controller = await start()
    async with _timers(controller) as tick:
        mgr.set_routing("api", _route("base"))
        _samples(mgr.adapters["api"], [latency] * 20, errors=errors)
        save = mgr.set_routing

        def commit(node_name, config):
            _check(mgr, controller, _route("base"), [FAILURE])
            save(node_name, config)

        with patch.object(mgr, "set_routing", side_effect=commit) as write:
            await tick()
            write.assert_called_once()
        _rolled_back(mgr, controller)


@pytest.mark.parametrize("label", ["stable", "base"])
@_run_async
async def test_move_standby_while_waiting(start, label):
    mgr, controller = await start(_route(extra=STANDBY))
    adapter = mgr.adapters["api"]
    async with _timers(controller) as tick:
        before = _draws(adapter)
        assert before == [(HOST, 39500)] * 90 + [(HOST, 39501)] * 10
        update = _route(label, extra=STANDBY)
        update.targets[1], update.targets[2] = update.targets[2], update.targets[1]
        status, _ = AdapterControlServer(adapter)._handle_set_routing(
            update.model_dump_json().encode()
        )
        assert status == 200
        assert adapter.routing == update
        assert _draws(adapter) == before
        _samples(adapter, [600] * 20)
        await tick()
        _rolled_back(mgr, controller, label)


@pytest.mark.parametrize("standby_port", [39500, 39501, 39502])
@pytest.mark.parametrize("latency, errors", [(600, 0), (100, 2)])
@_run_async
async def test_rollback_after_removing_standby(start, standby_port, latency, errors):
    standby = RoutingTarget(name="standby", port=standby_port, weight=0)
    mgr, controller = await start(_route(extra=standby))
    adapter = mgr.adapters["api"]
    async with _timers(controller, 2) as tick:
        before = _draws(adapter)
        assert before == [(HOST, 39500)] * 90 + [(HOST, 39501)] * 10
        mgr.set_routing("api", _route())
        assert _draws(adapter) == before
        _samples(adapter, [latency] * 20, errors=errors)
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_called_once()
        _rolled_back(mgr, controller, "stable")


@_run_async
async def test_promote_after_removing_shared_targets(start):
    stable, canary = _route().targets
    initial = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[
            canary,
            RoutingTarget(name="other", port=39501, weight=10),
            RoutingTarget(name="standby", port=39500, weight=0),
            stable.model_copy(update={"weight": 80}),
        ],
    )
    mgr, controller = await start(initial)
    async with _timers(controller, 2) as tick:
        mgr.set_routing("api", _route())
        _samples(mgr.adapters["api"], [500] * 20)
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_called_once()
        _check(mgr, controller, _route(pct=25), [PROMOTE])
        assert mgr.adapters["api"].target_metrics == {}
        mgr.set_routing("api", _route("base", 25))
        _samples(mgr.adapters["api"], [600] * 20)
        await tick()
        _rolled_back(mgr, controller, prior=[PROMOTE])


@pytest.mark.parametrize("label", ["stable", "base"])
@_run_async
async def test_rollback_drops_positive_weight_extra(start, label):
    other = RoutingTarget(name="other", port=39502, weight=10)
    mgr, controller = await start(_route(extra=other))
    async with _timers(controller) as tick:
        if label == "base":
            mgr.set_routing("api", _route(label, extra=other))
        _samples(mgr.adapters["api"], [600] * 20)
        await tick()
        _rolled_back(mgr, controller, label)


@_run_async
async def test_promotion_then_tail_failure(start):
    initial = _route(extra=STANDBY)
    mgr, controller = await start(initial)
    adapter = mgr.adapters["api"]
    async with _timers(controller) as tick:
        _samples(adapter, [900] * 30, "stable")
        _samples(adapter, [500] * 19)
        await tick()
        _check(mgr, controller, initial, [])
        assert controller.is_running
        _samples(adapter, [500])
        await tick()
        _check(mgr, controller, _route(pct=25), [PROMOTE])
        assert adapter.target_metrics == {}
        mgr.set_routing("api", _route("base", 25))
        _samples(adapter, [100] * 19 + [501])
        await tick()
        _rolled_back(mgr, controller, prior=[PROMOTE])


@_run_async
async def test_initial_sole_non_canary_and_reversed_order(start):
    mgr, controller = await start(_route("primary"))
    update = _route("base")
    update.targets.reverse()
    mgr.set_routing("api", update)
    async with _timers(controller) as tick:
        _samples(mgr.adapters["api"], [600] * 20)
        await tick()
        _rolled_back(mgr, controller)


def _unsafe(label, change):
    route = _route(label)
    stable, canary = route.targets
    if change == "header":
        return RoutingConfig(
            strategy=RoutingStrategy.HEADER,
            targets=route.targets,
            default_target=label,
            rules=[RoutingRule(header="X-Trial", value="trial", target="canary")],
        )
    if change == "weighted":
        return RoutingConfig(strategy=RoutingStrategy.WEIGHTED, targets=route.targets)
    if change == "locked":
        return route.model_copy(update={"locked": True})
    if change in ("duplicate stable", "duplicate canary"):
        port = 39500 if change == "duplicate stable" else 39501
        return _route(label, extra=RoutingTarget(name="alias", port=port, weight=0))
    if change == "missing canary":
        return RoutingConfig(
            strategy=RoutingStrategy.CANARY,
            targets=[RoutingTarget(name=label, port=39500, weight=100)],
        )
    index, fields = {
        "stable host": (0, {"host": "replacement.test"}),
        "stable port": (0, {"port": 39503}),
        "canary host": (1, {"host": "replacement.test"}),
        "canary port": (1, {"port": 39503}),
        "role": (1, {"name": "Canary"}),
    }[change]
    route.targets[index] = (stable, canary)[index].model_copy(update=fields)
    return route


@pytest.mark.parametrize("label", ["stable", "base"])
@pytest.mark.parametrize("latency, errors", [(600, 0), (100, 2)])
@pytest.mark.parametrize("change", [
    "locked", "stable host", "stable port", "canary host", "canary port",
    "header", "weighted", "duplicate stable", "duplicate canary", "role", "missing canary",
])
@_run_async
async def test_unsafe_rollback(start, label, latency, errors, change):
    mgr, controller = await start()
    async with _timers(controller) as tick:
        if label == "base":
            mgr.set_routing("api", _route(label))
        route = _unsafe(label, change)
        if change == "locked":
            mgr.lock_routing("api")
        else:
            mgr.set_routing("api", route.model_copy(deep=True))
        # Requests selected before an edit can finish under the old target name.
        _samples(mgr.adapters["api"], [latency] * 20, errors=errors)
        await tick()
        assert not controller.is_running
        _check(mgr, controller, route, [FAILURE])


@_run_async
async def test_cleared_routing_with_pending_samples(start):
    mgr, controller = await start()
    _samples(mgr.adapters["api"], [600] * 20)
    await mgr.apply(_config(None))
    async with _timers(controller) as tick:
        await tick()
        assert not controller.is_running
        _check(mgr, controller, None, [FAILURE])


@_run_async
async def test_canary_only_keeps_missing_stable_contract(start, caplog):
    mgr, controller = await start()
    route = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[RoutingTarget(name="canary", port=39501, weight=100)],
    )
    mgr.set_routing("api", route)
    _samples(mgr.adapters["api"], [600] * 20)
    async with _timers(controller) as tick:
        await tick()
        assert any(record.levelname == "ERROR" for record in caplog.records)
        _check(mgr, controller, route, [FAILURE], "rolled_back")


@_run_async
async def test_canary_only_from_start_keeps_missing_stable_contract(start, caplog):
    route = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[RoutingTarget(name="canary", port=39501, weight=100)],
    )
    mgr, controller = await start(route)
    _samples(mgr.adapters["api"], [600] * 20)
    async with _timers(controller) as tick:
        await tick()
        assert any(record.levelname == "ERROR" for record in caplog.records)
        _check(mgr, controller, route, [FAILURE], "rolled_back")


@pytest.mark.parametrize("port", [39501, 39503])
@_run_async
async def test_healthy_canary_only_completes_at_original_endpoint(start, port):
    initial = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[RoutingTarget(name="canary", port=39501)],
    )
    mgr, controller = await start(initial)
    route = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[RoutingTarget(name="canary", port=port)],
    )
    async with _timers(controller, 2) as tick:
        mgr.set_routing("api", route)
        _samples(mgr.adapters["api"], [500] * 20)
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_not_called()
        if port == 39501:
            _check(mgr, controller, route, [PROMOTE], "promoted")
        else:
            assert controller.is_running
            _check(mgr, controller, route, [])


@pytest.mark.parametrize("change", ["canary host", "canary port"])
@pytest.mark.parametrize("latency, errors", [(600, 0), (100, 2)])
@_run_async
async def test_canary_only_replacement_cannot_report_rollback(start, change, latency, errors):
    mgr, controller = await start()
    replacement = _unsafe("stable", change).targets[1]
    route = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[replacement.model_copy(update={"weight": 100})],
    )
    mgr.set_routing("api", route)
    _samples(mgr.adapters["api"], [latency] * 20, errors=errors)
    async with _timers(controller, 2) as tick:
        await tick()
        assert not controller.is_running
        _check(mgr, controller, route, [FAILURE])
        assert _draws(mgr.adapters["api"]) == [(replacement.host, replacement.port)] * 100


@_run_async
async def test_write_rejected_after_detection(start):
    mgr, controller = await start()
    _samples(mgr.adapters["api"], [600] * 20)
    async with _timers(controller) as tick:
        with patch.object(mgr, "set_routing", side_effect=RuntimeError("locked")) as write:
            await tick()
        write.assert_called_once()
        assert not controller.is_running
        _check(mgr, controller, _route(), [FAILURE])


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("latency, pct", [(600, 0), (500, 25)])
@_run_async
async def test_failed_state_replace_restores_route_and_samples(start, latency, pct, linked):
    mgr, controller = await start()
    adapter = mgr.adapters["api"]
    windows = {"stable": [900] * 30, "canary": [100] * 19 + [latency]}
    for target, samples in windows.items():
        _samples(adapter, samples, target)
    before = mgr.state.model_copy(deep=True)
    path = mgr.project_dir / BATON_DIR / STATE_FILE
    if linked:
        saved = path.rename(path.with_name("saved.json"))
        path.symlink_to(saved.name)

    def fail_replace(source, destination):
        assert destination == (path.resolve() if linked else path)
        assert adapter.routing == _route(pct=pct)
        assert adapter.target_metrics == {}
        assert mgr.state.adapters["api"].routing_config == adapter.routing.model_dump()
        raise OSError("state replacement failed")

    async with _timers(controller) as tick:
        with patch.object(Path, "replace", autospec=True, side_effect=fail_replace) as replace:
            await tick()
        replace.assert_called_once()
        assert controller.is_running == (pct != 0)
        _check(mgr, controller, _route(), [FAILURE] if pct == 0 else [])
        assert mgr.state == before
        assert load_state(mgr.project_dir) == before
        assert path.is_symlink() == linked
        _check_samples(adapter, windows)


@pytest.mark.parametrize("change", [
    "header", "weighted", "stable host", "stable port", "canary host", "canary port",
    "duplicate stable", "duplicate canary", "replacement at 100%",
])
@_run_async
async def test_healthy_replacement_after_reboot_cannot_promote(start, change):
    mgr, controller = await start()
    retired = mgr.adapters["api"]
    if change == "replacement at 100%":
        route = _route(pct=100)
        route.targets[1] = RoutingTarget(name="canary", port=39503, weight=100)
    else:
        route = _unsafe("stable", change)
    async with _timers(controller, 2) as tick:
        await mgr.apply(_config(route, other_port=19601))
        live = mgr.adapters["api"]
        assert live is not retired
        _samples(live, [500] * 20)
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_not_called()
        _check(mgr, controller, route, [])
        _check_samples(live, {"canary": [500] * 20})


@_run_async
async def test_healthy_original_endpoints_after_reboot_promote_once(start):
    mgr, controller = await start()
    retired = mgr.adapters["api"]
    route = _route(extra=STANDBY)
    route.targets.reverse()
    async with _timers(controller, 2) as tick:
        await mgr.apply(_config(route, other_port=19601))
        live = mgr.adapters["api"]
        assert live is not retired
        _samples(live, [500] * 20)
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_called_once()
        _check(mgr, controller, _route(pct=25), [PROMOTE])
        assert live.target_metrics == {}


@_run_async
async def test_paired_timers_use_live_adapter_after_reboot(start):
    mgr, controller = await start()
    retired = mgr.adapters["api"]
    async with _timers(controller, 2) as tick:
        _samples(retired, [500] * 20)
        await mgr.apply(_config(_route(), other_port=19601))
        live = mgr.adapters["api"]
        assert live is not retired
        assert mgr.adapters["other"].node.port == 19601
        assert live.target_metrics == {}
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_not_called()
        _check(mgr, controller, _route(), [])
        assert controller.is_running
        mgr.set_routing("api", _route("base", 25))
        _samples(live, [600] * 20)
        with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
            await tick()
            write.assert_called_once()
        _rolled_back(mgr, controller)


@_run_async
async def test_live_spike_supersedes_retired_healthy_samples(start):
    mgr, controller = await start()
    async with _timers(controller, 2) as tick:
        _samples(mgr.adapters["api"], [500] * 20)
        await mgr.apply(_config(_route(), other_port=19601))
        mgr.set_routing("api", _route("base", 25))
        _samples(mgr.adapters["api"], [600] * 20)
        await tick()
        _rolled_back(mgr, controller)


@_run_async
async def test_ambiguous_start_cannot_be_resolved_by_later_labels(start):
    mgr, controller = await start(_route("primary", extra=STANDBY))
    mgr.set_routing("api", _route())
    _samples(mgr.adapters["api"], [600] * 20)
    async with _timers(controller) as tick:
        await tick()
        assert not controller.is_running
        _check(mgr, controller, _route(), [FAILURE])


@_run_async
async def test_paired_timers_promote_once_then_rollback_after_dropping_standby(start):
    mgr, controller = await start(_route(extra=STANDBY))
    async with _timers(controller, 2) as tick:
        _samples(mgr.adapters["api"], [500] * 20)
        await tick()
        _check(mgr, controller, _route(pct=25), [PROMOTE])
        _samples(mgr.adapters["api"], [600] * 20)
        await tick()
        _rolled_back(mgr, controller, "stable", [PROMOTE])


def _p99(values):
    return sorted(values)[len(values) * 99 // 100]


def _check_samples(adapter, windows):
    actual = adapter.target_metrics
    assert set(actual) == set(windows)
    for name, values in windows.items():
        assert actual[name].requests_total == len(values)
        assert actual[name].status_2xx == len(values)
        assert actual[name].p99() == _p99(values)


def _reject_update(mgr, action):
    adapter = mgr.adapters["api"]
    handler = AdapterControlServer(adapter)
    if action == "invalid":
        data = _route().model_dump()
        data["targets"][0]["weight"] = 89
        status, _ = handler._handle_set_routing(json.dumps(data).encode())
        assert status == 400
    else:
        mgr.lock_routing("api")
        status, _ = handler._handle_set_routing(_route(pct=50).model_dump_json().encode())
        assert status == 423
        mgr.unlock_routing("api")


@pytest.mark.parametrize("seed", range(10))
@_run_async
async def test_canary_sequence(start, seed):
    actions = random.Random(seed).choices(
        [
            "spike", "tail", "short", "one", "limit", "fast", "stable",
            "rename", "invalid", "locked", "interrupt", "tick", "paired", "restart",
        ],
        weights=[15, 9, 7, 6, 9, 7, 5, 6, 4, 4, 5, 14, 5, 4],
        k=50,
    )
    batches = {
        "spike": [600] * 20,
        "tail": [100] * 19 + [501],
        "short": [500] * 19,
        "one": [500],
        "limit": [500] * 20,
        "fast": [100] * 20,
        "stable": [900] * 30,
    }
    outcome = ""
    for step, action in enumerate(actions):
        if step == 0 or outcome or action == "restart":
            mgr, controller = await start(directory=str(step))
            label, pct = "stable", 10
            events, windows, outcome = [], {}, ""
        adapter = mgr.adapters["api"]
        if action in batches:
            target = label if action == "stable" else "canary"
            _samples(adapter, batches[action], target)
            windows.setdefault(target, []).extend(batches[action])
        elif action == "rename":
            label = "base"
            mgr.set_routing("api", _route(label, pct))
            windows.clear()
        elif action in ("invalid", "locked"):
            _reject_update(mgr, action)
        elif action in ("interrupt", "tick", "paired"):
            samples = windows.get("canary", [])
            writes = 0
            if action != "interrupt" and len(samples) >= 20:
                if _p99(samples) > 500:
                    events.extend([FAILURE, ROLLBACK])
                    pct, outcome, writes = 0, "rolled_back", 1
                elif label == "stable":
                    # Existing healthy promotion requires both named roles.
                    pct = {10: 25, 25: 50, 50: 100}[pct]
                    events.append(PROMOTE)
                    writes = 1
                    if pct == 100:
                        outcome = "promoted"
            if writes:
                windows.clear()
            with patch.object(mgr, "set_routing", wraps=mgr.set_routing) as write:
                async with _timers(controller, 2 if action == "paired" else 1) as tick:
                    if action == "interrupt":
                        controller.stop()
                    await tick()
                    assert controller.is_running == (not outcome and action != "interrupt")
                    assert write.call_count == writes
        _check_samples(adapter, windows)
        _check(mgr, controller, _route(label, pct), events, outcome)
