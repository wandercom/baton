"""Tests for following service logs across collector restarts."""

from __future__ import annotations

import json
from random import Random

import pytest

from baton import service_log as service_log_module
from baton.cli import main
from baton.service_log import ServiceLogCollector


def _follow(tmp_path, monkeypatch, actions, **filters):
    """Collect one batch per poll and advance the writer only at poll boundaries."""

    class Finished(Exception):
        pass

    batches = []
    pending = []
    steps = iter(actions)

    def poll(_interval):
        batches.append(pending.copy())
        pending.clear()
        try:
            next(steps)
        except StopIteration:
            raise Finished from None

    monkeypatch.setattr(service_log_module.time, "sleep", poll)
    records = ServiceLogCollector.follow_history(tmp_path, poll_interval=0, **filters)
    with pytest.raises(Finished):
        for record in records:
            pending.append(record["message"])
    return batches


def test_logs_follow_zero_history(tmp_path, monkeypatch, capsys):
    ServiceLogCollector(tmp_path).handler("b", "stderr", "saved")

    def interrupt(_interval):
        raise KeyboardInterrupt

    monkeypatch.setattr(service_log_module.time, "sleep", interrupt)
    rc = main([
        "logs", "-f", "--dir", str(tmp_path),
        "--node", "b", "--level", "info", "--last", "0",
    ])

    assert rc == 130
    assert "saved" not in capsys.readouterr().out


@pytest.mark.parametrize("ending", [b"\r", b"\n", b"\r\n"])
@pytest.mark.parametrize("limit", [0, 1])
def test_follow_mixed_line_endings(tmp_path, monkeypatch, baton_dir, ending, limit):
    path = baton_dir / service_log_module.LOGS_FILE
    path.write_bytes(b'{"message": "saved"}' + ending)

    def actions():
        with path.open("ab") as stream:
            stream.write(b'{"message": "new"}\n')
        yield
        yield

    actual = _follow(tmp_path, monkeypatch, actions(), last_n=limit)
    assert actual == [["saved"] if limit else [], ["new"], []]


@pytest.mark.parametrize("blank", [b" \t\n", b"\xc2\xa0\n"])
@pytest.mark.parametrize("limit", [0, 2])
def test_logs_follow_skips_blank_lines(tmp_path, monkeypatch, baton_dir, capsys, blank, limit):
    path = baton_dir / service_log_module.LOGS_FILE
    path.touch()

    def append():
        with path.open("ab") as stream:
            stream.write(blank)
        ServiceLogCollector(tmp_path).handler("a", "stderr", "after")

    if limit:
        append()

    def poll(_interval):
        if path.stat().st_size:
            raise KeyboardInterrupt
        append()

    monkeypatch.setattr(service_log_module.time, "sleep", poll)
    rc = main([
        "logs", "-f", "--dir", str(tmp_path),
        "--node", "a", "--level", "error", "--last", str(limit),
    ])

    assert rc == 130
    captured = capsys.readouterr()
    assert captured.out.count("after") == 1
    assert captured.err == ""


@pytest.mark.parametrize("partial", [False, True])
def test_zero_history_keeps_writes_during_startup(tmp_path, monkeypatch, baton_dir, partial):
    path = baton_dir / service_log_module.LOGS_FILE
    payload = json.dumps({"message": "first"})
    split = 8 if partial else 0
    path.write_text(json.dumps({"message": "saved"}) + "\n" + payload[:split])

    def open_during_append(filename, *args, **kwargs):
        # Finish the write after the initial file check but before the first read.
        with path.open("a") as stream:
            stream.write(payload[split:] + "\n")
        ServiceLogCollector(tmp_path).handler("a", "stdout", "second")
        return open(filename, *args, **kwargs)

    monkeypatch.setattr(service_log_module, "open", open_during_append, raising=False)
    assert _follow(tmp_path, monkeypatch, [], last_n=0) == [["first", "second"]]


def test_zero_history_before_file_creation(tmp_path, monkeypatch):
    def actions():
        ServiceLogCollector(tmp_path).handler("a", "stdout", "first")
        ServiceLogCollector(tmp_path).handler("a", "stdout", "second")
        yield
        yield

    actual = _follow(tmp_path, monkeypatch, actions(), last_n=0)
    assert actual == [[], ["first", "second"], []]


def test_follow_limits_only_saved_records_before_file_creation(tmp_path, monkeypatch):
    filters = {"node": "a", "severity": "error"}

    def writes():
        ServiceLogCollector(tmp_path).handler("a", "stderr", "first")
        ServiceLogCollector(tmp_path).handler("a", "stderr", "second")
        yield
        yield

    def start_second_follower():
        # Both followers must be waiting for the same file when the writes begin.
        with monkeypatch.context() as patch:
            control = _follow(tmp_path, patch, writes(), last_n=0, **filters)
        assert control == [[], ["first", "second"], []]
        yield
        yield

    actual = _follow(tmp_path, monkeypatch, start_second_follower(), last_n=1, **filters)
    assert actual == [[], ["first", "second"], []]


@pytest.mark.parametrize("seed", range(10))
def test_follow_matching_appends_once_across_restarts(tmp_path, monkeypatch, seed):
    rng = Random(seed)
    levels = ("debug", "info", "warning", "error", "critical")
    minimum = seed % len(levels)
    ServiceLogCollector(tmp_path).handler("a", "stderr", "FATAL saved")
    expected = [[]]

    def actions():
        for restart in range(5):
            collector = ServiceLogCollector(tmp_path)
            batch = []
            for i in range(10):
                node = rng.choice(("a", "b"))
                level = rng.randrange(len(levels))
                stream = rng.choice(("stdout", "stderr"))
                message = f"{levels[level]} #{restart}-{i}"
                collector.handler(node, stream, message)
                if node == "a" and level >= minimum:
                    batch.append(message)
            # Identical messages are separate writes, even across restarts.
            collector.handler("a", "stdout", "FATAL repeated")
            expected.append(batch + ["FATAL repeated"])
            yield
            expected.append([])
            yield

    actual = _follow(
        tmp_path, monkeypatch, actions(), node="a", severity=levels[minimum], last_n=0,
    )
    assert actual == expected


@pytest.mark.parametrize(("filters", "matches"), [
    ({"node": "a"}, ["ready", "WARN retry"]),
    ({"node": "c"}, []),
    ({"severity": "warning"}, ["failed", "WARN retry"]),
    ({"node": "a", "severity": "warning"}, ["WARN retry"]),
])
def test_follow_independent_filters(tmp_path, monkeypatch, filters, matches):
    def write():
        collector = ServiceLogCollector(tmp_path)
        collector.handler("a", "stdout", "ready")
        collector.handler("b", "stderr", "failed")
        collector.handler("a", "stdout", "WARN retry")

    def actions():
        write()
        yield

    write()
    assert _follow(tmp_path, monkeypatch, actions(), **filters) == [matches, matches]


@pytest.mark.parametrize("limit", [1, 2, 5, 50])
def test_follow_limits_history_before_filtering(tmp_path, monkeypatch, limit):
    collector = ServiceLogCollector(tmp_path)
    for i in range(51):
        collector.handler("a", "stdout", str(i))
    collector.handler("b", "stdout", "other")

    def actions():
        restarted = ServiceLogCollector(tmp_path)
        for message in ("first", "second"):
            restarted.handler("a", "stdout", message)
        yield

    history = [str(i) for i in range(52 - limit, 51)]
    actual = _follow(tmp_path, monkeypatch, actions(), node="a", last_n=limit)
    assert actual == [history, ["first", "second"]]


@pytest.mark.parametrize("already_started", [False, True])
def test_follow_waits_for_complete_append(tmp_path, monkeypatch, baton_dir, already_started):
    path = baton_dir / service_log_module.LOGS_FILE
    payload = json.dumps({"message": "completed"})
    path.write_text(payload[:8] if already_started else "")

    def actions():
        if not already_started:
            with path.open("a") as stream:
                stream.write(payload[:8])
        yield
        for fragment in (payload[8:], "\n"):
            with path.open("a") as stream:
                stream.write(fragment)
            yield
        yield

    actual = _follow(tmp_path, monkeypatch, actions(), last_n=0)
    assert actual == [[], [], [], ["completed"], []]
