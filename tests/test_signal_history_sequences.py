"""Regression tests for limited signal history across partial runs."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from baton.adapter import Adapter
from baton.schemas import NodeSpec, SignalRecord
from baton.signals import SIGNALS_FILE, SignalAggregator

NODES = ("yard", "bridge")
START = datetime(2040, 1, 1, 8, tzinfo=timezone.utc)


@pytest.fixture
def adapters() -> dict[str, Adapter]:
    return {
        name: Adapter(NodeSpec(name=name, port=port), record_signals=True)
        for port, name in enumerate(NODES, start=15054)
    }


def _save_run(
    aggregator: SignalAggregator,
    adapters: dict[str, Adapter],
    nodes: tuple[str, ...],
    timestamp: str,
) -> list[SignalRecord]:
    snapshot = []
    for node in nodes:
        signal = SignalRecord(
            node_name=node,
            direction="inbound",
            method="GET",
            path="/loop",
            status_code=200,
            timestamp=timestamp,
        )
        adapters[node]._signals.append(signal)
        snapshot.append(signal)
    aggregator._collect()
    return snapshot


def test_skipped_bridge_keeps_original_timestamp(project_dir: Path, adapters):
    aggregator = SignalAggregator(adapters, project_dir)
    _save_run(aggregator, adapters, NODES, "2040-01-01T08:00:00Z")
    _save_run(aggregator, adapters, ("yard",), "2040-01-01T08:01:00Z")

    path = project_dir / ".baton" / SIGNALS_FILE
    before = path.read_bytes()
    history = SignalAggregator.load_history(project_dir)
    assert aggregator.buffer_size == len(history) == 3
    assert [(row["node_name"], row["timestamp"]) for row in history] == [
        ("yard", "2040-01-01T08:00:00Z"),
        ("bridge", "2040-01-01T08:00:00Z"),
        ("yard", "2040-01-01T08:01:00Z"),
    ]
    latest = aggregator.query(node="bridge", last_n=1)
    assert len(latest) == 1
    assert latest[0].timestamp == "2040-01-01T08:00:00Z"
    assert latest[0].path == "/loop"
    expected = [latest[0].model_dump()]
    assert SignalAggregator.load_history(project_dir, node="bridge") == expected
    saved = SignalAggregator.load_history(project_dir, node="bridge", last_n=1)
    assert path.read_bytes() == before
    assert saved == expected


@pytest.mark.parametrize("limit", [1, 9223372036854775808])
def test_bridge_history_limit(project_dir: Path, adapters, limit: int):
    aggregator = SignalAggregator(adapters, project_dir)
    _, bridge = _save_run(aggregator, adapters, NODES, "2040-01-01T08:00:00Z")
    _save_run(aggregator, adapters, ("yard",), "2040-01-01T08:01:00Z")

    assert aggregator.query(node="bridge", last_n=limit) == [bridge]
    saved = SignalAggregator.load_history(project_dir, node="bridge", last_n=limit)
    assert saved == [bridge.model_dump()]


@pytest.mark.parametrize("prefix", ["null\n", "\u00a0"])
def test_bridge_history_prefix(project_dir: Path, adapters, prefix: str):
    aggregator = SignalAggregator(adapters, project_dir)
    (bridge,) = _save_run(aggregator, adapters, ("bridge",), "2040-01-01T08:00:00Z")
    path = project_dir / ".baton" / SIGNALS_FILE
    path.write_text(prefix + path.read_text())

    saved = SignalAggregator.load_history(project_dir, node="bridge", last_n=1)
    assert saved == [bridge.model_dump()]


@pytest.mark.parametrize("prefix, limit", [("", 1), ("{\n", 1), ("null\n", -2)])
def test_bridge_history_after_damaged_row(project_dir: Path, prefix: str, limit: int):
    path = project_dir / ".baton" / SIGNALS_FILE
    path.parent.mkdir()
    history = (
        prefix + '{"node_name":"bridge","direction":"inbound","path":"/loop",'
        '"timestamp":"2040-01-01T08:00:00Z"}\n'
    )
    path.write_text(history)
    bridge = {
        "node_name": "bridge",
        "direction": "inbound",
        "path": "/loop",
        "timestamp": "2040-01-01T08:00:00Z",
    }

    saved = SignalAggregator.load_history(project_dir, node="bridge", last_n=limit)
    assert saved == ([bridge] if limit == 1 else [])
    assert path.read_text() == history


@pytest.mark.parametrize(
    "prefix", ["", "{\n", pytest.param("9" * 4301 + "\n", id="large-integer")]
)
def test_partial_bridge_history_with_older_prefix(project_dir: Path, prefix: str):
    path = project_dir / ".baton" / SIGNALS_FILE
    path.parent.mkdir()
    history = (
        prefix + '{"node_name":"bridge","direction":"inbound","path":"/loop",'
        '"timestamp":"2040-01-01T08:00:00Z"}\n'
        '{"node_name":"yard","direction":"inbound","path":"/loop",'
        '"timestamp":"2040-01-01T08:01:00Z"}\n'
    )
    path.write_text(history)

    saved = SignalAggregator.load_history(project_dir, node="bridge", last_n=2)
    assert saved == [
        {
            "node_name": "bridge",
            "direction": "inbound",
            "path": "/loop",
            "timestamp": "2040-01-01T08:00:00Z",
        }
    ]
    assert path.read_text() == history


def test_bridge_history_reports_recent_damage(project_dir: Path):
    path = project_dir / ".baton" / SIGNALS_FILE
    path.parent.mkdir()
    path.write_text('{\n{"node_name":"bridge"}\n')
    with pytest.raises(json.JSONDecodeError):
        SignalAggregator.load_history(project_dir, node="bridge", last_n=2)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6, 8, 9, 10])
def test_signal_history_sequences(project_dir: Path, adapters, seed: int):
    rng = random.Random(seed)
    aggregator = SignalAggregator(adapters, project_dir)
    path = project_dir / ".baton" / SIGNALS_FILE
    history = []
    mismatches = []

    for step in range(50):
        nodes = rng.choices([NODES, ("yard",), ("bridge",)], weights=[5, 3, 2])[0]
        timestamp = (START + timedelta(minutes=step)).strftime("%Y-%m-%dT%H:%M:%SZ")
        snapshot = _save_run(aggregator, adapters, nodes, timestamp)
        history.extend(snapshot)

        before = path.read_bytes()
        saved = SignalAggregator.load_history(project_dir)
        assert aggregator.buffer_size == len(saved) == len(history)
        assert saved == [signal.model_dump() for signal in history]
        current = [row for row in saved if row["timestamp"] == timestamp]
        assert [row["node_name"] for row in current] == list(nodes)

        for node in (None, *NODES):
            matches = [s for s in history if node is None or s.node_name == node]
            limit = rng.choice([1, 2, 3, 5, 10])
            latest = aggregator.query(node=node, last_n=limit)
            assert latest == matches[-limit:]
            rows = SignalAggregator.load_history(project_dir, node=node, last_n=limit)
            expected = [signal.model_dump() for signal in latest]
            # Finish all 50 actions even if a limited read loses a signal.
            if rows != expected:
                mismatches.append((step, node, limit, expected, rows))
        assert path.read_bytes() == before

    if mismatches:
        step, node, limit, expected, rows = mismatches[0]
        assert rows == expected, (step, node, limit)
