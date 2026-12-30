"""Regression tests for local span history reads."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from baton.state import read_jsonl
from baton.tracing import JsonlExporter, SpanData


def _steps(trace: int) -> list[SpanData]:
    spans = []
    for step in range(1, 8):
        start = trace * 1000 + step * 100
        spans.append(
            SpanData(
                name=f"step-{step}",
                trace_id=f"{trace:032x}",
                span_id=f"{trace * 10 + step:016x}",
                parent_span_id=spans[-1].span_id if spans else "",
                start_time_ns=start,
                end_time_ns=start + step * 3,
                attributes={"transition": f"{step - 1}->{step}"},
                status="error" if step % 3 == 0 else "ok",
            )
        )
    return spans


@pytest.mark.parametrize("count", [1, 7])
def test_zero_count_preserves_history(project_dir: Path, count: int):
    spans = _steps(1)[:count]
    expected = [asdict(span) for span in spans]
    JsonlExporter(project_dir).export(spans)

    assert read_jsonl(project_dir, "spans.jsonl", last_n=0) == []
    assert read_jsonl(project_dir, "spans.jsonl") == expected
    assert read_jsonl(project_dir, "spans.jsonl", last_n=1) == expected[-1:]


@pytest.mark.parametrize("seed", range(10))
def test_span_history_sequences(project_dir: Path, seed: int):
    rng = random.Random(seed)
    exporter = JsonlExporter(project_dir)
    path = project_dir / ".baton" / "spans.jsonl"
    history = []
    statuses = Counter()
    elapsed = Counter()
    last_transition = {}
    previous = []

    # Shuffle a weighted set so even the rare actions occur in every run.
    actions = (
        ["full"] * 8
        + ["empty"] * 4
        + ["partial"] * 10
        + ["reordered"] * 8
        + ["repeat"] * 6
        + ["read"] * 14
    )
    rng.shuffle(actions)
    for index, action in enumerate(actions, 1):
        context = (seed, index, action)
        if action == "read":
            limit = rng.choice([0, 1, 3, 7, len(history) + 1])
            start = max(0, len(history) - limit)
            tail = read_jsonl(project_dir, "spans.jsonl", last_n=limit)
            assert tail == history[start:], context
        else:
            batch = _steps(index)
            if action == "empty":
                batch = []
            elif action == "partial":
                batch = batch[: rng.randrange(1, len(batch))]
            elif action == "reordered":
                rng.shuffle(batch)
            elif action == "repeat" and previous:
                batch = previous

            for span in batch:
                history.append(asdict(span))
                statuses[span.status] += 1
                elapsed[span.trace_id] += span.end_time_ns - span.start_time_ns
                last_transition[span.trace_id] = span.attributes["transition"]
            exporter.export(batch)
            if batch:
                previous = batch

        rows = read_jsonl(project_dir, "spans.jsonl")
        assert rows == history, context
        lines = path.read_text().splitlines() if path.exists() else []
        assert [json.loads(line) for line in lines] == history, context
        assert Counter(row["status"] for row in rows) == statuses, context
        totals = Counter()
        for row in rows:
            totals[row["trace_id"]] += row["end_time_ns"] - row["start_time_ns"]
        assert totals == elapsed, context
        assert {
            row["trace_id"]: row["attributes"]["transition"] for row in rows
        } == last_transition, context
