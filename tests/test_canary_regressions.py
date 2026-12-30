"""Regression tests for canary routing, evaluation and selection."""

from pathlib import Path
from unittest.mock import Mock, patch

from baton.adapter import AdapterMetrics
from baton.canary import CanaryController, centroid_select
from baton.dora import EventType
from baton.schemas import RoutingConfig, RoutingStrategy, RoutingTarget


def _evaluate(requests, latency_ms, project_dir=None):
    metrics = AdapterMetrics(requests_total=requests, status_2xx=requests)
    for _ in range(requests):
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

    lifecycle.set_routing.assert_called_once()
    node, config = lifecycle.set_routing.call_args.args
    assert node == "api"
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
