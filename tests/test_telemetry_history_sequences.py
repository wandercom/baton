"""Sequence tests for persisted telemetry history."""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from unittest.mock import AsyncMock, patch

import pytest

from baton.cli import main
from baton.dashboard import DashboardSnapshot, NodeSnapshot
from baton.schemas import CircuitSpec, CircuitState
from baton.state import append_jsonl
from baton.telemetry import METRICS_FILE, TelemetryCollector


# Seed 1 draws a clean save followed by a zero-limit read.
ACTIONS = {
    "clean": 15,
    "changed": 12,
    "missing": 10,
    "retry": 8,
    "tied": 8,
    "concurrent": 8,
    "cancel": 5,
    "fresh": 6,
    "positive": 10,
    "zero": 13,
    "unlimited": 5,
}


class History:
    def __init__(self, project_dir: Path, circuit: CircuitSpec, collect: AsyncMock):
        self.project_dir = project_dir
        self.collect = collect
        self.collector = TelemetryCollector(
            {}, CircuitState(circuit_name=circuit.name), circuit, project_dir
        )
        self.stages = [node.name for node in circuit.nodes]
        self.attempts = 0
        self.expected: list[dict] = []

    def snapshot(self, outcome: str) -> DashboardSnapshot:
        stages = self.stages[:-1] if outcome == "missing" else self.stages
        timestamp = f"2024-01-01T00:00:{len(self.expected):02d}Z"
        if outcome == "tied" and self.expected:
            timestamp = self.expected[-1]["timestamp"]
        return DashboardSnapshot(
            timestamp=timestamp,
            nodes={
                name: NodeSnapshot(
                    name=name,
                    requests_total=self.attempts,
                    requests_failed=int(outcome == "changed" and index == 1),
                )
                for index, name in enumerate(stages)
            },
        )

    async def save(self, outcome: str = "clean"):
        self.attempts += 1
        snapshot = self.snapshot(outcome)
        self.collect.return_value = snapshot
        self.expected.append(asdict(snapshot))
        await self.collector.flush_now()
        assert self.collect.await_count == self.attempts

    async def retry(self):
        self.attempts += 1
        self.collect.side_effect = OSError("collection failed")
        await self.collector.flush_now()
        self.collect.side_effect = None
        self.check_disk()
        await self.save()

    async def cancel(self):
        started = asyncio.Event()

        async def pending(*args):
            started.set()
            await asyncio.Future()

        self.attempts += 1
        self.collect.side_effect = pending
        task = asyncio.create_task(self.collector.run())
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
        finally:
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=5)
            self.collect.side_effect = None
            assert task in done, "Collector did not stop after cancellation"
            task.result()
        assert not self.collector.is_running
        assert self.collect.await_count == self.attempts
        self.check_disk()

    def check_disk(self):
        path = self.project_dir / ".baton" / METRICS_FILE
        lines = path.read_text().splitlines() if path.exists() else []
        assert [json.loads(line) for line in lines] == self.expected
        assert TelemetryCollector.load_history(self.project_dir) == self.expected


@pytest.fixture
def offline_collect():
    with patch("baton.telemetry.collect", new_callable=AsyncMock) as collect:
        yield collect


@pytest.fixture
def history(project_dir: Path, sample_circuit: CircuitSpec, offline_collect: AsyncMock):
    return History(project_dir, sample_circuit, offline_collect)


async def test_save_then_zero(history: History):
    await history.save()
    assert TelemetryCollector.load_history(history.project_dir, last_n=0) == []
    history.check_disk()


@pytest.mark.parametrize("limit", [1, 0])
def test_metrics_last(history: History, capsys, limit: int):
    asyncio.run(history.save())
    assert main(["metrics", "--last", str(limit), "--dir", str(history.project_dir)]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out) == (history.expected if limit else [])
    history.check_disk()


@pytest.mark.parametrize("options", [[], ["--node", "api"]])
def test_metrics_zero_trailing_blank(project_dir: Path, monkeypatch, capsys, options: list[str]):
    monkeypatch.chdir(project_dir)
    path = project_dir / ".baton" / METRICS_FILE
    path.parent.mkdir()
    data = (
        '{"timestamp":"2024-01-01T00:00:00Z","nodes":{"api":{"name":"api"},'
        '"service":{"name":"service"},"db":{"name":"db"}}}\n\n'
    )
    path.write_text(data)
    assert main(["metrics", "--last", "0", *options]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert output.out == "[]\n"
    assert path.read_text() == data


@pytest.mark.parametrize("limit", [1, 0])
def test_metrics_empty_prometheus(project_dir: Path, monkeypatch, capsys, limit: int):
    monkeypatch.chdir(project_dir)
    assert main(["metrics", "--last", str(limit), "--prometheus"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "No metrics data found. Run 'baton up' with telemetry first.\n"


async def test_retry_after_failed_collection(history: History):
    await history.save()
    await history.retry()
    assert history.attempts == 3
    history.check_disk()


async def test_cancel_during_collection(history: History):
    await history.save()
    await history.cancel()
    assert history.attempts == 2
    await history.save()
    history.check_disk()


async def test_history_sequences(
    project_dir: Path, sample_circuit: CircuitSpec, offline_collect: AsyncMock
):
    started = monotonic()
    load = TelemetryCollector.load_history
    for seed in range(10):
        rng = random.Random(seed)
        actions = rng.choices(list(ACTIONS), weights=list(ACTIONS.values()), k=50)
        if seed == 1:
            assert actions[:2] == ["clean", "zero"]

        project = project_dir / str(seed)
        project.mkdir()
        offline_collect.reset_mock()
        run = History(project, sample_circuit, offline_collect)
        for step, action in enumerate(actions):
            context = (seed, step, action)
            if action in ("clean", "changed", "missing", "tied"):
                await run.save(action)
            elif action == "retry":
                await run.retry()
            elif action == "cancel":
                await run.cancel()
            elif action == "fresh":
                # An independent writer must be visible on the next read.
                record = asdict(run.snapshot("clean"))
                append_jsonl(project, METRICS_FILE, record)
                run.expected.append(record)
                run.check_disk()
            elif action == "concurrent":
                reads = [
                    asyncio.to_thread(load, project, last_n=n)
                    for n in (None, 1, 3, 0)
                ]
                results = await asyncio.gather(*reads)
                assert results == [
                    run.expected,
                    run.expected[-1:],
                    run.expected[-3:],
                    [],
                ], context
            elif action == "positive":
                limit = rng.randint(1, len(run.expected) + 2)
                assert load(project, last_n=limit) == run.expected[-limit:], context
            elif action == "zero":
                assert load(project, last_n=0) == [], context
                run.check_disk()
            else:
                assert action == "unlimited"
                assert load(project, last_n=None) == run.expected, context

        run.check_disk()
        assert load(project, last_n=2) == run.expected[-2:], seed
        assert load(project, last_n=0) == [], seed
        run.check_disk()

    assert monotonic() - started < 30
