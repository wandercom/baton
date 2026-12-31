"""Canary rollback across routing edits, promotions and timer boundaries."""

import asyncio
import json
import random
from unittest.mock import patch

import pytest

from baton.adapter import Adapter, AdapterMetrics
from baton.adapter_control import AdapterControlServer
from baton.canary import CanaryController
from baton.dora import EVENTS_FILE, EventType
from baton.lifecycle import LifecycleManager
from baton.schemas import (
    AdapterState,
    CircuitConfig,
    CircuitState,
    NodeSpec,
    RoutingConfig,
    RoutingRule,
    RoutingStrategy,
    RoutingTarget,
)
from baton.state import load_state, read_jsonl


HOST = "127.0.0.1"
STANDBY = RoutingTarget(name="standby", port=39502, weight=0)
ROLLBACK = [EventType.FAILURE_DETECTED, EventType.CANARY_ROLLBACK]


def _route(label="stable", weight=10, extra=None):
    targets = [
        RoutingTarget(
            name=label, port=39500, weight=100 - weight - (extra.weight if extra else 0),
        ),
        RoutingTarget(name="canary", port=39501, weight=weight),
    ]
    if extra:
        targets.append(extra)
    return RoutingConfig(strategy=RoutingStrategy.CANARY, targets=targets)


def _samples(adapter, latencies, name="canary", errors=0):
    metrics = adapter._target_metrics.setdefault(name, AdapterMetrics())
    for index, latency in enumerate(latencies):
        metrics.requests_total += 1
        metrics.record_status(503 if index < errors else 200)
        metrics.record_latency(latency)


def _draws(adapter):
    endpoints = []
    with patch("baton.adapter.random.randint", side_effect=range(1, 101)):
        for _ in range(100):
            backend, _ = adapter._select_backend_named()
            assert backend is not None
            endpoints.append((backend.host, backend.port))
    return endpoints


class Rollout:
    def __init__(self, project_dir, config):
        self.project_dir = project_dir
        self.adapter = Adapter(NodeSpec(name="api", port=19500), record_signals=False)
        self.control = AdapterControlServer(self.adapter)
        self.manager = LifecycleManager(project_dir)
        self.manager._adapters["api"] = self.adapter
        self.manager._state = CircuitState(adapters={"api": AdapterState(node_name="api")})
        self.manager.set_routing("api", config)
        self.controller = CanaryController(
            self.adapter, "api", self.manager, project_dir=project_dir, eval_interval=0,
        )
        self.controller._running = True

    def events(self):
        return [event["type"] for event in read_jsonl(self.project_dir, EVENTS_FILE)]

    def check(self, config, events, outcome="", running=True):
        assert self.adapter.routing == config
        saved = load_state(self.project_dir)
        assert saved is not None
        assert saved.adapters["api"].routing_config == config.model_dump(mode="json")
        assert self.controller.is_running is running
        assert self.controller.outcome == outcome
        assert self.events() == events
        if outcome:
            port = 39500 if outcome == "rolled_back" else 39501
            assert _draws(self.adapter) == [(HOST, port)] * 100

    def rollback(self, label, promoted=False):
        previous = [EventType.CANARY_PROMOTE] if promoted else []
        write = self.manager.set_routing

        def commit(node, config):
            assert self.controller.outcome == ""
            assert self.events() == previous + [EventType.FAILURE_DETECTED]
            write(node, config)

        with patch.object(self.manager, "set_routing", side_effect=commit) as writer:
            self.controller._evaluate()
            writer.assert_called_once()
        self.check(_route(label, 0), previous + ROLLBACK, "rolled_back", False)


def test_seed_3_rename_then_spike(project_dir):
    rollout = Rollout(project_dir, _route())
    rollout.manager.set_routing("api", _route("base"))
    _samples(rollout.adapter, [600] * 20)
    rollout.rollback("base")


@pytest.mark.parametrize("change", ["unchanged", "replacement", "locked"])
def test_pending_timer_after_apply(project_dir, change):
    rollout = Rollout(project_dir, _route())
    rollout.manager._circuit = CircuitConfig(
        nodes=[NodeSpec(name="api", port=19500)],
    ).to_circuit_spec()
    timer = rollout.controller.run()
    try:
        timer.send(None)
        rollout.manager.set_routing("api", _route("base"))
        _samples(rollout.adapter, [600] * 20)
        if change != "unchanged":
            replacement = RoutingConfig(
                strategy=RoutingStrategy.CANARY,
                locked=change == "locked",
                targets=[
                    RoutingTarget(name="stable", port=39502, weight=90),
                    RoutingTarget(name="canary", port=39503, weight=10),
                ],
            )
            config = CircuitConfig(
                nodes=[NodeSpec(name="api", port=19502)],
                routing={"api": replacement},
            )
            with (
                patch.object(Adapter, "start"),
                patch.object(AdapterControlServer, "start"),
                patch("baton.audit_sidecar.AuditSidecar.start"),
                patch("baton.lifecycle.create_span_exporter", return_value=None),
            ):
                asyncio.run(rollout.manager.apply(config))
            current = rollout.manager.adapters["api"]
            assert current is not rollout.adapter
            assert current.routing == replacement
            rollout.adapter = current
        with pytest.raises(StopIteration):
            timer.send(None)
    finally:
        timer.close()

    if change == "unchanged":
        rollout.check(_route("base", 0), ROLLBACK, "rolled_back", False)
    else:
        rollout.check(replacement, [EventType.FAILURE_DETECTED], running=False)


@pytest.mark.parametrize("other_port", [19600, 19601])
@pytest.mark.parametrize(("latency", "errors"), [(600, 0), (100, 2)])
def test_pending_rollback_after_other_node_apply(project_dir, other_port, latency, errors):
    manager = LifecycleManager(project_dir)

    def apply(port):
        config = CircuitConfig(
            nodes=[NodeSpec(name="api", port=19500), NodeSpec(name="other", port=port)],
            routing={"api": _route()},
        )
        with (
            patch.object(Adapter, "start"),
            patch.object(AdapterControlServer, "start"),
            patch("baton.audit_sidecar.AuditSidecar.start"),
            patch("baton.lifecycle.create_span_exporter", return_value=None),
        ):
            asyncio.run(manager.apply(config))
        return manager.adapters["api"]

    original = apply(19600)
    controller = CanaryController(
        original, "api", manager, project_dir=project_dir, eval_interval=0,
    )
    timer = controller.run()
    try:
        timer.send(None)
        _samples(original, [latency] * 20, errors=errors)
        current = apply(other_port)
        assert (current is original) == (other_port == 19600)
        assert current.routing == _route()
        with pytest.raises(StopIteration):
            timer.send(None)
    finally:
        timer.close()

    assert not controller.is_running
    assert controller.outcome == "rolled_back"
    assert current.routing == _route(weight=0)
    saved = load_state(project_dir)
    assert saved is not None
    assert saved.adapters["api"].routing_config == _route(weight=0).model_dump(mode="json")
    assert _draws(current) == [(HOST, 39500)] * 100
    assert [event["type"] for event in read_jsonl(project_dir, EVENTS_FILE)] == ROLLBACK


def test_renamed_stable_server_errors(project_dir):
    rollout = Rollout(project_dir, _route())
    rollout.manager.set_routing("api", _route("base"))
    _samples(rollout.adapter, [100] * 20, errors=2)
    rollout.rollback("base")


def test_sole_non_canary_at_construction(project_dir):
    rollout = Rollout(project_dir, _route("base"))
    _samples(rollout.adapter, [600] * 20)
    rollout.rollback("base")


def test_canary_first_with_new_standby(project_dir):
    rollout = Rollout(project_dir, _route())
    update = _route("base", extra=STANDBY)
    update.targets.reverse()
    rollout.manager.set_routing("api", update)
    _samples(rollout.adapter, [600] * 20)
    rollout.rollback("base")


def test_ambiguous_at_construction(project_dir):
    rollout = Rollout(project_dir, _route("base", extra=STANDBY))
    rollout.manager.set_routing("api", _route())
    _samples(rollout.adapter, [600] * 20)
    rollout.controller._evaluate()
    rollout.check(_route(), [EventType.FAILURE_DETECTED], running=False)


@pytest.mark.parametrize("label", ["stable", "base"])
def test_move_standby_while_waiting(project_dir, label):
    rollout = Rollout(project_dir, _route(extra=STANDBY))
    before = _draws(rollout.adapter)
    assert before == [(HOST, 39500)] * 90 + [(HOST, 39501)] * 10
    update = _route(label)
    update.targets.insert(1, STANDBY)
    status, _ = rollout.control._handle_set_routing(update.model_dump_json().encode())
    assert status == 200
    assert rollout.adapter.routing == update
    assert _draws(rollout.adapter) == before
    _samples(rollout.adapter, [600] * 20)
    rollout.rollback(label)


@pytest.mark.parametrize("label", ["stable", "base"])
def test_extra_target_with_traffic(project_dir, label):
    other = RoutingTarget(name="other", port=39502, weight=10)
    rollout = Rollout(project_dir, _route(extra=other))
    if label == "base":
        rollout.manager.set_routing("api", _route(label, extra=other))
    _samples(rollout.adapter, [600] * 20)
    rollout.rollback(label)


def test_promote_at_limit_then_renamed_tail_spike(project_dir):
    rollout = Rollout(project_dir, _route(extra=STANDBY))
    _samples(rollout.adapter, [900] * 30, "stable")
    _samples(rollout.adapter, [500] * 19)
    rollout.controller._evaluate()
    rollout.check(_route(extra=STANDBY), [])
    _samples(rollout.adapter, [500])
    rollout.controller._evaluate()
    rollout.check(_route(weight=25), [EventType.CANARY_PROMOTE])
    assert rollout.adapter.target_metrics == {}
    rollout.manager.set_routing("api", _route("base", 25))
    _samples(rollout.adapter, [100] * 19 + [501])
    rollout.rollback("base", promoted=True)


@pytest.mark.parametrize("errors", [0, 2], ids=["latency", "server_errors"])
@pytest.mark.parametrize("label", ["base", "stable"])
@pytest.mark.parametrize("change", [
    "locked", "stable_host", "stable_port", "canary_port", "canary_host",
    "header", "canary_role", "duplicate_stable", "duplicate_canary",
])
def test_unsafe_route(project_dir, change, label, errors):
    rollout = Rollout(project_dir, _route())
    rollout.manager.set_routing("api", _route(label))
    config = _route(label)
    stable, canary = config.targets
    if change == "locked":
        rollout.manager.lock_routing("api")
    elif change == "header":
        config = RoutingConfig(
            strategy=RoutingStrategy.HEADER,
            default_target=label,
            rules=[RoutingRule(header="X-Route", value="trial", target="canary")],
            targets=config.targets,
        )
    elif change.startswith("duplicate"):
        target = stable if change == "duplicate_stable" else canary
        config.targets.append(target.model_copy(update={"name": "alias", "weight": 0}))
    elif change == "canary_role":
        config.targets[1] = canary.model_copy(update={"name": "trial"})
    else:
        index = int(change.startswith("canary"))
        update = {"host": "replacement.test"} if change.endswith("host") else {"port": 39503}
        config.targets[index] = config.targets[index].model_copy(update=update)

    if change != "locked":
        rollout.manager.set_routing("api", config)
    before = rollout.adapter.routing.model_copy(deep=True)
    _samples(rollout.adapter, [100 if errors else 600] * 20, errors=errors)
    rollout.controller._evaluate()
    rollout.check(before, [EventType.FAILURE_DETECTED], running=False)


def test_absent_routing_after_samples(project_dir):
    rollout = Rollout(project_dir, _route())
    _samples(rollout.adapter, [600] * 20)
    rollout.adapter.clear_routing()
    saved = load_state(project_dir)
    rollout.controller._evaluate()
    assert not rollout.controller.is_running
    assert rollout.controller.outcome == ""
    assert rollout.adapter.routing is None
    assert load_state(project_dir) == saved
    assert rollout.events() == [EventType.FAILURE_DETECTED]


def test_canary_only_contract(project_dir):
    config = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[RoutingTarget(name="canary", port=39501, weight=100)],
    )
    rollout = Rollout(project_dir, config)
    before = config.model_copy(deep=True)
    saved = load_state(project_dir)
    rollout.controller._rollback()
    assert rollout.controller.outcome == "rolled_back"
    assert not rollout.controller.is_running
    assert rollout.adapter.routing == before
    assert load_state(project_dir) == saved
    assert rollout.events() == []


@pytest.mark.parametrize("port", [39500, 39501])
def test_promotion_removes_endpoint_alias(project_dir, port):
    alias = RoutingTarget(name="alias", port=port, weight=0)
    rollout = Rollout(project_dir, _route(extra=alias))
    _samples(rollout.adapter, [100] * 20)
    rollout.controller._evaluate()
    rollout.check(_route(weight=25), [EventType.CANARY_PROMOTE])
    _samples(rollout.adapter, [600] * 20)
    rollout.rollback("stable", promoted=True)


@pytest.mark.parametrize("change", [{"host": "replacement.test"}, {"port": 39503}])
def test_canary_only_replacement(project_dir, change):
    rollout = Rollout(project_dir, _route())
    config = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[RoutingTarget(name="canary", port=39501, weight=100).model_copy(update=change)],
    )
    rollout.manager.set_routing("api", config)
    _samples(rollout.adapter, [600] * 20)
    rollout.controller._evaluate()
    rollout.check(config, [EventType.FAILURE_DETECTED], running=False)


def test_rollback_propagates_save_failure(project_dir):
    rollout = Rollout(project_dir, _route())
    _samples(rollout.adapter, [600] * 20)
    with patch("baton.lifecycle.save_state", side_effect=OSError("save failed")):
        with pytest.raises(OSError, match="save failed"):
            rollout.controller._evaluate()
    assert not rollout.controller.is_running
    assert rollout.controller.outcome == ""
    assert rollout.events() == [EventType.FAILURE_DETECTED]


def _timers(controller, action):
    # sleep(0) yields once. Park both loops before releasing either timer.
    timers = [controller.run() for _ in range(2 if action == "paired" else 1)]
    try:
        for timer in timers:
            timer.send(None)
        if action == "interrupt":
            controller.stop()
        for timer in timers:
            try:
                timer.send(None)
            except StopIteration:
                assert not controller.is_running
    finally:
        for timer in timers:
            timer.close()


def _p99(samples):
    return sorted(samples)[len(samples) * 99 // 100]


@pytest.mark.parametrize("action", ["interrupt", "paired"])
def test_pending_spike_at_timer_boundary(project_dir, action):
    rollout = Rollout(project_dir, _route())
    _samples(rollout.adapter, [600] * 20)
    manager = rollout.manager
    with patch.object(manager, "set_routing", wraps=manager.set_routing) as writer:
        _timers(rollout.controller, action)
    if action == "interrupt":
        writer.assert_not_called()
        rollout.check(_route(), [], running=False)
        assert rollout.adapter.target_metrics["canary"].requests_total == 20
    else:
        writer.assert_called_once()
        rollout.check(_route(weight=0), ROLLBACK, "rolled_back", False)


ACTIONS = [
    "spike", "tail", "short", "one", "limit", "fast", "stable", "rename",
    "invalid", "locked", "interrupt", "tick", "paired", "restart",
]
WEIGHTS = [15, 9, 7, 6, 9, 7, 5, 6, 4, 4, 5, 14, 5, 4]
BATCHES = {
    "spike": [600] * 20,
    "tail": [100] * 19 + [501],
    "short": [500] * 19,
    "one": [500],
    "limit": [500] * 20,
    "fast": [100] * 20,
    "stable": [900] * 30,
}


@pytest.mark.parametrize("seed", range(10))
def test_rollout_sequence(project_dir, seed):
    actions = random.Random(seed).choices(ACTIONS, weights=WEIGHTS, k=50)
    if seed == 3:
        assert actions[4:6] == ["rename", "spike"]

    outcome = ""
    for step, action in enumerate(actions):
        if step == 0 or outcome or action == "restart":
            rollout = Rollout(project_dir / str(step), _route())
            label, weight, outcome = "stable", 10, ""
            events = []
            windows = {}
            running = True

        if action in BATCHES:
            target = label if action == "stable" else "canary"
            batch = BATCHES[action]
            _samples(rollout.adapter, batch, target)
            windows.setdefault(target, []).extend(batch)
        elif action == "rename":
            label = "base"
            rollout.manager.set_routing("api", _route(label, weight))
            windows.clear()
        elif action == "invalid":
            body = _route(label, weight).model_dump(mode="json")
            body["targets"][0]["weight"] -= 1
            status, _ = rollout.control._handle_set_routing(json.dumps(body).encode())
            assert status == 400
        elif action == "locked":
            rollout.manager.lock_routing("api")
            body = _route(weight=50).model_dump_json().encode()
            status, _ = rollout.control._handle_set_routing(body)
            assert status == 423
            rollout.manager.unlock_routing("api")
        elif action in ("interrupt", "tick", "paired"):
            manager = rollout.manager
            with patch.object(manager, "set_routing", wraps=manager.set_routing) as writer:
                _timers(rollout.controller, action)
            samples = windows.get("canary", [])
            writes = 0
            if action != "interrupt" and len(samples) >= 20:
                if _p99(samples) > 500:
                    weight = 0
                    events.extend(ROLLBACK)
                    outcome = "rolled_back"
                    writes = 1
                elif label == "stable":
                    weight = {10: 25, 25: 50, 50: 100}[weight]
                    events.append(EventType.CANARY_PROMOTE)
                    if weight == 100:
                        outcome = "promoted"
                    writes = 1
            running = action != "interrupt" and not outcome
            assert writer.call_count == writes
            if writes:
                windows.clear()

        rollout.check(
            _route(label, weight), events, outcome,
            running=running,
        )
        metrics = rollout.adapter.target_metrics
        assert metrics.keys() == windows.keys()
        for name, samples in windows.items():
            assert metrics[name].requests_total == len(samples)
            assert metrics[name].p99() == _p99(samples)
