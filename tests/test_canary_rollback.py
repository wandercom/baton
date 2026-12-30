"""Socket-free latency rollback checks against the live and saved routing tables."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from baton.adapter import Adapter, AdapterMetrics
from baton.adapter_control import AdapterControlServer
from baton.canary import CanaryController
from baton.dora import EVENTS_FILE, EventType
from baton.lifecycle import LifecycleManager
from baton.routing import header_route
from baton.schemas import (
    AdapterState,
    CircuitState,
    NodeSpec,
    RoutingConfig,
    RoutingStrategy,
    RoutingTarget,
)
from baton.state import load_state, read_jsonl

ODDS = {
    "spike": 15,
    "tail": 9,
    "short": 7,
    "one": 6,
    "limit": 9,
    "fast": 7,
    "stable": 5,
    "rename": 6,
    "invalid": 4,
    "locked": 4,
    "interrupt": 5,
    "tick": 14,
    "pair": 5,
    "restart": 4,
}
SAMPLES = {
    "spike": [600.0] * 20,
    "tail": [100.0] * 19 + [501.0],
    "short": [600.0] * 19,
    "one": [100.0],
    "limit": [500.0] * 20,
    "fast": [100.0] * 101,
    "stable": [900.0] * 30,
}
NODE = NodeSpec(name="n", port=19500)
INITIAL = RoutingConfig(
    strategy=RoutingStrategy.CANARY,
    targets=[
        RoutingTarget(name="stable", host="stable.test", port=39500, weight=90),
        RoutingTarget(name="canary", host="canary.test", port=39501, weight=10),
    ],
)
BASE, TRIAL = INITIAL.targets


def _p99(samples: list[float]) -> float:
    window = sorted(samples[-1000:])
    return window[99 * len(window) // 100] if window else 0.0


def _advance(loop) -> bool:
    """Drive run() to its next sleep(0), or observe its return."""
    try:
        yielded = loop.send(None)
        assert yielded is None, "timer"
        return True
    except StopIteration:
        return False


class Rollout:
    """Track expected decisions independently of the controller across restarts."""

    def __init__(self, root: Path):
        self.root = root
        self.adapter = Adapter(NODE, record_signals=False)
        self.control = AdapterControlServer(self.adapter)
        self.manager = LifecycleManager(root)
        self.manager._adapters[NODE.name] = self.adapter
        self.manager._state = CircuitState(adapters={NODE.name: AdapterState(node_name=NODE.name)})
        self.events: list[str] = []
        self.start()

    def start(self):
        self.manager.set_routing(NODE.name, INITIAL)
        self.controller = CanaryController(
            self.adapter, NODE.name, self.manager, project_dir=self.root, eval_interval=0
        )
        self.weight = 10
        self.label = "stable"
        self.outcome = ""
        self.samples: dict[str, list[float]] = {}

    def inject(self, action: str):
        name = self.label if action == "stable" else "canary"
        metrics = self.adapter._target_metrics.setdefault(name, AdapterMetrics())
        values = SAMPLES[action]
        metrics.requests_total += len(values)
        metrics.status_2xx += len(values)
        for value in values:
            metrics.record_latency(value)
        self.samples.setdefault(name, []).extend(values)

    def evaluate(self, action: str):
        values = self.samples.get("canary", [])
        if action != "interrupt" and len(values) >= 20:
            if _p99(values) > 500:
                self.weight = 0
                self.outcome = "rolled_back"
                self.events.extend([EventType.FAILURE_DETECTED, EventType.CANARY_ROLLBACK])
                self.samples.clear()
            elif self.label == "stable":
                self.weight = {10: 25, 25: 50, 50: 100}[self.weight]
                if self.weight == 100:
                    self.outcome = "promoted"
                self.events.append(EventType.CANARY_PROMOTE)
                self.samples.clear()

        if action == "tick":
            self.controller._evaluate()
            return

        # Both timers are waiting before either can evaluate. Evaluation is synchronous.
        loops = [self.controller.run() for _ in range(2 if action == "pair" else 1)]
        try:
            for loop in loops:
                assert _advance(loop) and self.controller.is_running, "start"
            if action == "interrupt":
                self.controller.stop()
            for loop in loops:
                waiting = _advance(loop)
                assert waiting == (action == "pair" and not self.outcome), "termination"
            if self.controller.is_running:
                self.controller.stop()
                for loop in loops:
                    assert not _advance(loop), "stop"
        finally:
            for loop in loops:
                loop.close()

    def step(self, action: str):
        if action in SAMPLES:
            self.inject(action)
        elif action == "restart":
            self.start()
        elif action == "rename":
            route = self.adapter.routing
            assert route is not None
            current = route.model_dump()
            current["targets"][0]["name"] = "base"
            self.manager.set_routing(NODE.name, RoutingConfig.model_validate(current))
            self.label = "base"
            self.samples.clear()
        elif action == "invalid":
            status, _ = self.control._handle_set_routing(b'{"strategy":"canary","targets":[]}')
            assert status == 400, "invalid route accepted"
        elif action == "locked":
            self.manager.lock_routing(NODE.name)
            try:
                status, _ = self.control._handle_set_routing(INITIAL.model_dump_json().encode())
                assert status == 423, "lock ignored"
            finally:
                self.manager.unlock_routing(NODE.name)
        else:
            assert action in ("tick", "pair", "interrupt"), "unknown action"
            self.evaluate(action)
        self.check()

    def check(self):
        route = self.adapter.routing
        assert route is not None
        assert not route.locked and route.strategy == INITIAL.strategy, "route"
        assert json.loads(self.control._handle_routing()) == route.model_dump(), "listing"
        saved = load_state(self.root)
        assert saved is not None
        assert saved.adapters[NODE.name].routing_config == route.model_dump()
        events = read_jsonl(self.root, EVENTS_FILE)
        assert [(e["node_name"], e["type"]) for e in events] == [
            (NODE.name, kind) for kind in self.events
        ], "events"
        assert not self.controller.is_running, "still running"
        assert self.controller.outcome == self.outcome, "outcome"
        if self.outcome:
            expected = BASE if self.outcome == "rolled_back" else TRIAL
            endpoints = []
            with patch("baton.adapter.random.randint", side_effect=range(1, 101)):
                for _draw in range(100):
                    backend, _ = self.adapter._select_backend_named()
                    assert backend is not None
                    endpoints.append((backend.host, backend.port))
            assert endpoints == [(expected.host, expected.port)] * 100
        assert [(t.name, t.host, t.port, t.weight) for t in route.targets] == [
            (self.label, BASE.host, BASE.port, 100 - self.weight),
            ("canary", TRIAL.host, TRIAL.port, self.weight),
        ], "targets"
        metrics = self.adapter.target_metrics
        assert metrics.keys() == self.samples.keys(), "metrics reset"
        for name, values in self.samples.items():
            assert metrics[name].status_2xx == len(values)
            assert metrics[name].requests_total == len(values), "count"
            assert metrics[name].p99() == _p99(values), "p99"


@pytest.fixture
def rollout(project_dir: Path) -> Rollout:
    return Rollout(project_dir)


def test_seed_3_rollback_after_stable_rename(rollout):
    """Minimal seed 3 trace: only the stable label changes before the spike."""
    rollout.step("rename")
    rollout.step("spike")
    rollout.step("tick")
    assert rollout.controller.outcome == "rolled_back"


@pytest.mark.parametrize("change", ["header", "stable_host", "canary_port", "locked"])
def test_blocked_rollback_preserves_live_and_saved_route(rollout, change):
    rollout.step("rename")
    if change == "header":
        route = header_route(
            [("base", BASE.host, BASE.port), ("canary", TRIAL.host, TRIAL.port)],
            "X-Variant", [("trial", "canary")], "base",
        )
        rollout.manager.set_routing(NODE.name, route)
    elif change == "locked":
        rollout.manager.lock_routing(NODE.name)
    else:
        current = rollout.adapter.routing.model_dump()
        if change == "stable_host":
            current["targets"][0]["host"] = "replacement.test"
        else:
            current["targets"][1]["port"] = 39502
        rollout.manager.set_routing(NODE.name, RoutingConfig.model_validate(current))

    before = rollout.adapter.routing.model_dump()
    rollout.inject("spike")
    loop = rollout.controller.run()
    try:
        assert _advance(loop) and rollout.controller.is_running
        assert not _advance(loop)
    finally:
        loop.close()

    assert not rollout.controller.is_running
    assert rollout.controller.outcome == ""
    assert rollout.adapter.routing.model_dump() == before
    saved = load_state(rollout.root)
    assert saved is not None
    assert saved.adapters[NODE.name].routing_config == before
    events = read_jsonl(rollout.root, EVENTS_FILE)
    assert [event["type"] for event in events] == [EventType.FAILURE_DETECTED]


def test_waits_for_twentieth_canary_request(rollout):
    rollout.step("short")
    rollout.step("tick")
    assert rollout.adapter.routing == INITIAL
    rollout.step("one")
    rollout.step("tick")
    assert rollout.controller.outcome == "rolled_back"


def test_exact_latency_limit_promotes(rollout):
    rollout.step("limit")
    rollout.step("tick")
    assert rollout.adapter.routing.targets[1].weight == 25


@pytest.mark.parametrize(
    ("extra_name", "extra_weight"), [(None, 0), ("standby", 0), ("other", 0), ("other", 10)]
)
def test_rollback_before_first_promotion(rollout, extra_name, extra_weight):
    host = "127.0.0.1"
    targets = [
        {"name": "stable", "host": host, "port": 39500, "weight": 90 - extra_weight},
        {"name": "canary", "host": host, "port": 39501, "weight": 10},
    ]
    if extra_name:
        targets.append({"name": extra_name, "host": host, "port": 39502, "weight": extra_weight})
    body = json.dumps({"strategy": "canary", "targets": targets}).encode()
    status, _ = rollout.control._handle_set_routing(body)
    assert status == 200
    controller = CanaryController(
        rollout.adapter, NODE.name, rollout.manager, project_dir=rollout.root
    )

    rollout.inject("spike")
    controller._evaluate()
    assert controller.outcome == "rolled_back"
    current = rollout.adapter.routing
    assert [t.weight for t in current.targets] == [100, 0]
    saved = load_state(rollout.root)
    assert saved is not None
    assert saved.adapters[NODE.name].routing_config == current.model_dump()
    assert [e["type"] for e in read_jsonl(rollout.root, EVENTS_FILE)] == [
        EventType.FAILURE_DETECTED,
        EventType.CANARY_ROLLBACK,
    ]
    with patch("baton.adapter.random.randint", side_effect=range(1, 101)):
        for _draw in range(100):
            backend, _ = rollout.adapter._select_backend_named()
            assert backend is not None
            assert (backend.host, backend.port) == ("127.0.0.1", 39500)


@pytest.mark.parametrize("standby", [False, True])
def test_rollback_after_promotion_with_optional_standby(rollout, standby):
    targets = [
        RoutingTarget(name="stable", port=39500, weight=90),
        RoutingTarget(name="canary", port=39501, weight=10),
    ]
    if standby:
        targets.append(RoutingTarget(name="standby", port=39502, weight=0))
    route = RoutingConfig(strategy=RoutingStrategy.CANARY, targets=targets)
    status, _ = rollout.control._handle_set_routing(route.model_dump_json().encode())
    assert status == 200
    controller = CanaryController(
        rollout.adapter, NODE.name, rollout.manager, project_dir=rollout.root
    )

    rollout.inject("limit")
    controller._evaluate()
    assert [t.weight for t in rollout.adapter.routing.targets] == [75, 25]
    rollout.inject("spike")
    controller._evaluate()
    assert controller.outcome == "rolled_back"
    current = rollout.adapter.routing
    assert [t.weight for t in current.targets] == [100, 0]
    saved = load_state(rollout.root)
    assert saved is not None
    assert saved.adapters[NODE.name].routing_config == current.model_dump()
    assert [e["type"] for e in read_jsonl(rollout.root, EVENTS_FILE)] == [
        EventType.CANARY_PROMOTE,
        EventType.FAILURE_DETECTED,
        EventType.CANARY_ROLLBACK,
    ]
    with patch("baton.adapter.random.randint", side_effect=range(1, 101)):
        for _draw in range(100):
            backend, _ = rollout.adapter._select_backend_named()
            assert backend is not None
            assert (backend.host, backend.port) == ("127.0.0.1", 39500)


def test_single_tail_sample_above_limit_rolls_back(rollout):
    rollout.step("tail")
    rollout.step("tick")
    assert rollout.controller.outcome == "rolled_back"


def test_slow_stable_requests_do_not_trigger_canary_rollback(rollout):
    rollout.step("stable")
    rollout.step("tick")
    rollout.step("fast")
    rollout.step("tick")
    assert rollout.adapter.routing.targets[1].weight == 25


def test_empty_targets_rejected_without_losing_samples(rollout):
    rollout.step("short")
    rollout.step("invalid")


def test_locked_update_rejected_without_losing_samples(rollout):
    rollout.step("short")
    rollout.step("locked")


def test_interrupted_timer_leaves_spike_pending(rollout):
    rollout.step("spike")
    rollout.step("interrupt")
    assert rollout.adapter.routing == INITIAL


def test_two_timers_record_only_one_rollback(rollout):
    rollout.step("spike")
    rollout.step("pair")
    assert rollout.controller.outcome == "rolled_back"


def test_ten_seeded_rollouts(project_dir: Path):
    started = time.monotonic()
    failures = []
    for seed in range(10):
        actions = random.Random(seed).choices(list(ODDS), weights=list(ODDS.values()), k=50)
        root = project_dir / str(seed)
        run = Rollout(root)
        for index, action in enumerate(actions, 1):
            try:
                run.step(action)
            except AssertionError as error:
                # Finish all 500 draws, isolating subsequent actions from a failed rollout.
                failures.append((seed, index, action, str(error)))
                run = Rollout(root / str(index))
                continue
            if run.outcome:
                run.start()
    assert time.monotonic() - started < 30
    assert not failures, failures[0]
