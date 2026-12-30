"""Regression tests for canary routing, evaluation and selection.

S-baton-368-1 explicitly requires this separate file and excludes test_canary.py
from edits, an exception to the one-file-per-module convention.
"""

from pathlib import Path
from unittest.mock import Mock, patch

from baton.adapter import AdapterMetrics
from baton.canary import CanaryController, centroid_select
from baton.dora import EventType
from baton.schemas import RoutingConfig, RoutingStrategy, RoutingTarget


def _routing_update(latencies, project_dir=None):
    requests = len(latencies)
    metrics = AdapterMetrics(requests_total=requests, status_2xx=requests)
    for latency_ms in latencies:
        metrics.record_latency(latency_ms)

    routing = RoutingConfig(
        strategy=RoutingStrategy.CANARY,
        targets=[
            RoutingTarget(name="stable", host="stable.test", port=8101, weight=90),
            RoutingTarget(name="canary", host="canary.test", port=8202, weight=10),
        ],
    )
    adapter = Mock(routing=routing, target_metrics={"canary": metrics})
    lifecycle = Mock()
    controller = CanaryController(adapter, "api", lifecycle, project_dir=project_dir)
    controller._evaluate()
    return lifecycle.set_routing


def _evaluate(requests, latency_ms, project_dir=None):
    update = _routing_update([latency_ms] * requests, project_dir)
    update.assert_called_once()
    node, config = update.call_args.args
    assert node == "api"
    assert config.strategy == RoutingStrategy.CANARY
    return {t.name: (t.host, t.port, t.weight) for t in config.targets}


def test_promotion_at_minimum_requests_preserves_endpoints():
    assert _evaluate(requests=20, latency_ms=100) == {
        "stable": ("stable.test", 8101, 75),
        "canary": ("canary.test", 8202, 25),
    }


def test_promotion_at_p99_limit():
    assert _evaluate(requests=30, latency_ms=500)["canary"][2] == 25


def test_rollback_preserves_endpoints_and_reports_failure_before_rollback():
    project = Path("sample-project")
    with patch("baton.canary.record_event") as record_event:
        targets = _evaluate(requests=30, latency_ms=501, project_dir=project)

    assert targets == {
        "stable": ("stable.test", 8101, 100),
        "canary": ("canary.test", 8202, 0),
    }
    assert [call.args for call in record_event.call_args_list] == [
        (project, EventType.FAILURE_DETECTED, "api"),
        (project, EventType.CANARY_ROLLBACK, "api"),
    ]


def test_centroid_normalizes_each_metric_by_its_range():
    # Raw distance favors C because latency dominates the other metrics.
    candidates = {"A": (0, 100, 100), "B": (1, 1000, 200), "C": (2, 500, 300)}
    assert centroid_select(candidates) == "B"


def test_below_minimum_requests_leaves_routing_unchanged():
    _routing_update([100] * 19).assert_not_called()


def test_mixed_latencies_preserve_canary_strategy_at_p99_boundary():
    for peak, weight in [(500, 25), (501, 0)]:
        update = _routing_update([100] * 29 + [peak])
        update.assert_called_once()
        node, config = update.call_args.args
        assert node == "api"
        assert config.strategy == RoutingStrategy.CANARY
        assert {t.name: t.weight for t in config.targets} == {
            "stable": 100 - weight,
            "canary": weight,
        }


def test_centroid_normalizes_error_rate():
    candidates = {"A": (0, 100, 100), "B": (90, 200, 200), "C": (40, 300, 300)}
    assert centroid_select(candidates) == "B"


def test_centroid_normalizes_throughput():
    candidates = {"A": (0, 100, 100), "B": (1, 200, 1000), "C": (2, 300, 500)}
    assert centroid_select(candidates) == "B"
