"""Boundary cases for DORA timing, rollback attribution, and reporting."""

from datetime import datetime, timedelta, timezone

from baton.dora import (
    DORAMetrics,
    _compute_change_failure_rate,
    _compute_lead_times,
    _compute_mttr,
    _filter_window,
    format_dora,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _event(seconds: int, node: str = "api") -> dict:
    timestamp = START + timedelta(seconds=seconds)
    return {"timestamp": timestamp.isoformat(), "node_name": node}


def _signal(seconds: int, status: int, node: str = "api") -> dict:
    return {**_event(seconds, node), "status_code": status}


def test_window_includes_cutoff_but_excludes_previous_microsecond():
    before = {"timestamp": (START - timedelta(microseconds=1)).isoformat()}
    at_cutoff = _event(0)

    assert _filter_window([before, at_cutoff], START) == [at_cutoff]


def test_lead_time_uses_first_healthy_signal_per_deployment():
    deployments = [_event(0), _event(10)]
    signals = [
        _signal(17, 204),
        _signal(5, 200),
        _signal(0, 200),
        _signal(-1, 200),
        _signal(11, 200, "worker"),
        _signal(13, 399),
    ]

    assert _compute_lead_times(deployments, signals) == [0.0, 3.0]


def test_lead_time_excludes_informational_and_error_responses():
    signals = [
        _signal(1, 100),
        _signal(2, 199),
        _signal(3, 400),
        _signal(4, 200),
    ]

    assert _compute_lead_times([_event(0)], signals) == [4.0]


def test_rollback_after_each_deployment_counts_both_as_failed():
    deployments = [_event(10), _event(0)]
    rollbacks = [_event(5), _event(15)]

    assert _compute_change_failure_rate(deployments, rollbacks) == (1.0, 2)


def test_repeated_rollbacks_after_second_deployment_count_once():
    deployments = [_event(0), _event(10)]
    rollbacks = [_event(15), _event(16)]

    assert _compute_change_failure_rate(deployments, rollbacks) == (0.5, 1)


def test_recovery_must_be_strictly_later_on_the_same_node():
    recoveries = [_event(20), _event(0), _event(2, "worker"), _event(7)]

    assert _compute_mttr([_event(0)], recoveries) == [7.0]


def test_report_shows_recovery_cycle_count():
    metrics = DORAMetrics(mttr_p50=7.0, failure_count=3)

    assert "  Recovery cycles:     3" in format_dora(metrics).splitlines()
