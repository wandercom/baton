"""Regression tests for service log history boundaries and collector restarts."""

from __future__ import annotations

import builtins
import io
import json
import locale
import os
import random

import pytest

from baton import service_log as service_log_module
from baton.cli import main
from baton.service_log import LOGS_FILE, SEVERITIES, ServiceLogCollector


def _polls(monkeypatch, records, *actions):
    """Collect messages between sleeps, including one final idle interval."""
    batches = []
    messages = []

    def poll(_interval):
        batches.append(messages.copy())
        messages.clear()
        if len(batches) > len(actions):
            raise KeyboardInterrupt
        action = actions[len(batches) - 1]
        if action is not None:
            action()

    monkeypatch.setattr(service_log_module.time, "sleep", poll)
    with pytest.raises(KeyboardInterrupt):
        for record in records:
            messages.append(record["message"])
    return batches


def _cli(root, monkeypatch, capsys, last, append):
    polls = 0

    def poll(_interval):
        nonlocal polls
        polls += 1
        if polls == 2:
            raise KeyboardInterrupt
        append()

    monkeypatch.setattr(service_log_module.time, "sleep", poll)
    status = main([
        "logs", "-f", "--node", "a", "--level", "error",
        "--last", str(last), "--dir", str(root),
    ])
    captured = capsys.readouterr()
    assert status == 130
    assert captured.err == ""
    assert polls == 2
    lines = [line for line in captured.out.splitlines() if line.startswith("[")]
    assert all("] [ERROR   ] [a:stderr] " in line for line in lines)
    return [line.split("] ", 3)[3] for line in lines]


def _after_check(monkeypatch, path, append):
    """Interleave a writer after the first metadata snapshot of this file."""
    target = path.stat()
    stat = os.stat
    fstat = os.fstat
    fired = False

    def checked(result):
        nonlocal fired
        if not fired and os.path.samestat(target, result):
            fired = True
            append()
        return result

    def check_path(*args, **kwargs):
        return checked(stat(*args, **kwargs))

    def check_file(fd):
        return checked(fstat(fd))

    monkeypatch.setattr(os, "stat", check_path)
    monkeypatch.setattr(os, "fstat", check_file)


def test_cli_zero_history_after_restart(tmp_path, monkeypatch, capsys):
    ServiceLogCollector(tmp_path).handler("a", "stderr", "old")

    def restart():
        ServiceLogCollector(tmp_path).handler("a", "stderr", "fresh")

    assert _cli(tmp_path, monkeypatch, capsys, 0, restart) == ["fresh"]


@pytest.mark.parametrize("seed", range(10))
def test_successive_collectors(tmp_path, monkeypatch, seed):
    rng = random.Random(seed)
    node = rng.choice(("a", "b"))
    minimum = seed % len(SEVERITIES)
    ServiceLogCollector(tmp_path).handler(node, "stderr", "FATAL old")
    records = ServiceLogCollector.follow_history(
        tmp_path, node=node, severity=SEVERITIES[minimum], last_n=0,
    )
    expected = [[]]
    actions = []

    def write_batch(writes):
        collector = ServiceLogCollector(tmp_path)
        for name, _, message in writes:
            collector.handler(name, "stdout", message)

    for batch in range(5):
        writes = [
            (name, rank, f"{level.upper()} {batch} {name}")
            for name in ("a", "b")
            for rank, level in enumerate(SEVERITIES)
        ]
        writes.append((node, 4, "FATAL repeat"))
        rng.shuffle(writes)
        expected.append([
            message for name, rank, message in writes
            if name == node and rank >= minimum
        ])
        expected.append([])
        actions.extend([lambda writes=writes: write_batch(writes), None])

    assert _polls(monkeypatch, records, *actions) == expected


@pytest.mark.parametrize(("node", "severity", "expected"), [
    ("a", None, ["ready", "WARN retry"]),
    (None, "warning", ["failed", "WARN retry"]),
    ("a", "warning", ["WARN retry"]),
])
def test_independent_filters(tmp_path, monkeypatch, node, severity, expected):
    ServiceLogCollector(tmp_path).handler("a", "stderr", "FATAL old")
    records = ServiceLogCollector.follow_history(
        tmp_path, node=node, severity=severity, last_n=0,
    )

    def append():
        collector = ServiceLogCollector(tmp_path)
        collector.handler("a", "stdout", "ready")
        collector.handler("b", "stderr", "failed")
        collector.handler("a", "stdout", "WARN retry")

    assert _polls(monkeypatch, records, append, None) == [[], expected, []]


def test_missing_file_has_no_history(tmp_path, monkeypatch):
    records = ServiceLogCollector.follow_history(tmp_path, last_n=1)

    def create():
        for message in ("first", "second"):
            ServiceLogCollector(tmp_path).handler("a", "stderr", message)

    assert _polls(monkeypatch, records, create, None) == [[], ["first", "second"], []]


def test_limit_before_node_filter_and_startup_writes(baton_dir, monkeypatch):
    collector = ServiceLogCollector(baton_dir.parent)
    collector.handler("a", "stdout", "older")
    collector.handler("a", "stdout", "recent")
    collector.handler("b", "stdout", "other")

    def append():
        collector.handler("a", "stdout", "first")
        collector.handler("a", "stdout", "second")

    _after_check(monkeypatch, baton_dir / LOGS_FILE, append)
    records = ServiceLogCollector.follow_history(baton_dir.parent, node="a", last_n=2)
    assert _polls(monkeypatch, records, None) == [["recent", "first", "second"], []]


def _default_encoding(monkeypatch, path, codec):
    original = builtins.open

    def open_log(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if str(file) == str(path) and "b" not in mode and encoding in (None, "locale"):
            encoding = codec
        return original(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_log)
    monkeypatch.setattr(io, "open", open_log)
    monkeypatch.setattr(locale, "getencoding", lambda: codec)
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: codec)


@pytest.mark.parametrize("at_start", [True, False])
def test_split_character_waits_for_lf(baton_dir, monkeypatch, at_start):
    path = baton_dir / LOGS_FILE
    _default_encoding(monkeypatch, path, "utf-8")
    ServiceLogCollector(baton_dir.parent).handler("a", "stdout", "old")
    payload = json.dumps({"message": "café"}, ensure_ascii=False).encode("utf-8")
    split = payload.index(b"\xc3") + 1

    def append(data):
        with path.open("ab") as stream:
            stream.write(data)

    def start():
        append(payload[:split])

    if at_start:
        start()
    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=0)
    batches = _polls(
        monkeypatch, records, None if at_start else start, None,
        lambda: append(payload[split:]), lambda: append(b"\n"), None,
    )
    assert batches == [[], [], [], [], ["café"], []]


@pytest.mark.parametrize("ending", [b"\r", b"\r\n", b"\n"])
@pytest.mark.parametrize("last_n", [0, 1])
def test_saved_line_endings(baton_dir, monkeypatch, ending, last_n):
    path = baton_dir / LOGS_FILE
    path.write_bytes(b'{"message": "saved"}' + ending)

    def append():
        with path.open("ab") as stream:
            stream.write(b'{"message": "new"}\n')

    _after_check(monkeypatch, path, append)
    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=last_n)
    expected = ["saved", "new"] if last_n else ["new"]
    assert _polls(monkeypatch, records, None) == [expected, []]


@pytest.mark.parametrize("ending", [b"\r", b"\r\n", b"\n"])
def test_live_line_endings(baton_dir, monkeypatch, ending):
    path = baton_dir / LOGS_FILE
    path.touch()

    def append():
        with path.open("ab") as stream:
            for message in ("first", "second"):
                stream.write(json.dumps({"message": message}).encode() + ending)

    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=0)
    assert _polls(monkeypatch, records, append, None) == [[], ["first", "second"], []]


@pytest.fixture(params=["iso-8859-1", "utf-8"])
def encoded_log(baton_dir, monkeypatch, request):
    path = baton_dir / LOGS_FILE
    path.touch()
    _default_encoding(monkeypatch, path, request.param)

    def write_blank_and_record():
        with path.open("a", encoding=request.param) as stream:
            stream.write("\u00a0\n")
        assert path.read_bytes() == "\u00a0\n".encode(request.param)
        ServiceLogCollector(baton_dir.parent).handler("a", "stderr", "after")

    return write_blank_and_record


def test_cli_live_blank(tmp_path, monkeypatch, capsys, encoded_log):
    assert _cli(tmp_path, monkeypatch, capsys, 0, encoded_log) == ["after"]


def test_cli_restart_with_blank(tmp_path, monkeypatch, capsys, encoded_log):
    assert _cli(tmp_path, monkeypatch, capsys, 0, encoded_log) == ["after"]

    def restart():
        ServiceLogCollector(tmp_path).handler("a", "stderr", "next")

    assert _cli(tmp_path, monkeypatch, capsys, 0, restart) == ["next"]


def test_cli_saved_blank_and_startup_writes(tmp_path, monkeypatch, capsys, encoded_log):
    encoded_log()

    def append():
        for message in ("next", "final"):
            ServiceLogCollector(tmp_path).handler("a", "stderr", message)

    _after_check(monkeypatch, tmp_path / ".baton" / LOGS_FILE, append)
    assert _cli(tmp_path, monkeypatch, capsys, 2, lambda: None) == ["after", "next", "final"]


@pytest.mark.parametrize("last_n", [None, -1, 1, 2, 10**20])
def test_saved_limit_matches_history(baton_dir, monkeypatch, last_n):
    root = baton_dir.parent
    collector = ServiceLogCollector(root)
    collector.handler("a", "stdout", "older")
    with (baton_dir / LOGS_FILE).open("a") as stream:
        stream.write("  \n")
    collector.handler("a", "stdout", "recent")
    expected = ServiceLogCollector.load_history(root, last_n=last_n)
    records = ServiceLogCollector.follow_history(root, last_n=last_n)
    assert _polls(monkeypatch, records) == [[row["message"] for row in expected]]


def test_archive_before_first_iteration(baton_dir, monkeypatch):
    root = baton_dir.parent
    ServiceLogCollector(root).handler("a", "stderr", "FATAL old")
    records = ServiceLogCollector.follow_history(root, node="a", severity="error", last_n=0)
    (baton_dir / LOGS_FILE).rename(baton_dir / "service_logs.previous")

    def recreate():
        ServiceLogCollector(root).handler("a", "stderr", "fresh")

    assert _polls(monkeypatch, records, recreate) == [[], ["fresh"]]


def test_same_size_replacement_before_first_iteration(baton_dir, monkeypatch):
    path = baton_dir / LOGS_FILE
    line = b'{"message": "repeat"}\n'
    path.write_bytes(line)
    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=0)

    # Even identical bytes are live when the path points to a new file.
    path.rename(baton_dir / "service_logs.previous")
    path.write_bytes(line)
    assert _polls(monkeypatch, records, None) == [["repeat"], []]


@pytest.mark.parametrize("extra", [False, True])
def test_truncate_and_regrow_before_first_iteration(baton_dir, monkeypatch, extra):
    path = baton_dir / LOGS_FILE
    path.write_bytes(b'{"message": "saved"}\n')
    original = path.stat()
    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=0)

    with path.open("wb") as stream:
        stream.write(b'{"message": "fresh"}\n')
        if extra:
            stream.write(b'{"message": "another"}\n')
    assert os.path.samestat(original, path.stat())
    expected = ["fresh", "another"] if extra else ["fresh"]
    assert _polls(monkeypatch, records, None) == [expected, []]


def test_regrown_log_resets_partial_character_and_history(baton_dir, monkeypatch):
    path = baton_dir / LOGS_FILE
    _default_encoding(monkeypatch, path, "utf-8")
    path.write_bytes(b'{"message": "old"}\n{"message": "old"}\n{"message": "x')
    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=1)

    # The old byte boundary now falls between the two bytes of é.
    path.write_bytes(b'{"message": "one"}\n{"message": "two"}\n{"message": "\xc3\xa9"}\n')
    assert _polls(monkeypatch, records, None) == [["one", "two", "é"], []]


def test_cli_archive_before_first_iteration(baton_dir, monkeypatch, capsys):
    root = baton_dir.parent
    ServiceLogCollector(root).handler("a", "stderr", "FATAL old")
    follow = ServiceLogCollector.follow_history

    def archive(*args, **kwargs):
        records = follow(*args, **kwargs)
        (baton_dir / LOGS_FILE).rename(baton_dir / "service_logs.previous")
        return records

    def recreate():
        ServiceLogCollector(root).handler("a", "stderr", "fresh")

    monkeypatch.setattr(ServiceLogCollector, "follow_history", staticmethod(archive))
    assert _cli(root, monkeypatch, capsys, 0, recreate) == ["fresh"]


def test_partial_record_does_not_use_history_slot(baton_dir, monkeypatch):
    path = baton_dir / LOGS_FILE
    path.write_bytes(b'{"message": "saved"}\n{"message": "pending"}')
    records = ServiceLogCollector.follow_history(baton_dir.parent, last_n=1)

    def finish():
        with path.open("ab") as stream:
            stream.write(b"\n")

    assert _polls(monkeypatch, records, finish, None) == [["saved"], ["pending"], []]


def test_cli_saved_blank(tmp_path, monkeypatch, capsys, encoded_log):
    encoded_log()
    assert _cli(tmp_path, monkeypatch, capsys, 2, lambda: None) == ["after"]


@pytest.mark.parametrize(("node", "severity"), [
    ("", ""),
    ("A", "warning"),
    ("a", "WARNING"),
    ("a", "warn"),
    (None, None),
])
def test_filter_spellings_match_history(tmp_path, monkeypatch, node, severity):
    collector = ServiceLogCollector(tmp_path)
    collector.handler("a", "stdout", "ready")
    collector.handler("A", "stderr", "failed")
    collector.handler("a", "stdout", "wArN retry")
    expected = ServiceLogCollector.load_history(tmp_path, node=node, severity=severity)
    records = ServiceLogCollector.follow_history(tmp_path, node=node, severity=severity)
    assert _polls(monkeypatch, records) == [[row["message"] for row in expected]]


def test_two_followers_of_linked_log(baton_dir, monkeypatch):
    root = baton_dir.parent
    target = root / "linked.jsonl"
    target.touch()
    (baton_dir / LOGS_FILE).symlink_to(target)
    ServiceLogCollector(root).handler("a", "stdout", "saved")
    first = ServiceLogCollector.follow_history(root, last_n=1)
    second = ServiceLogCollector.follow_history(root, last_n=1)

    def interrupt(_interval):
        pytest.fail("Follower polled with a complete record waiting")

    monkeypatch.setattr(service_log_module.time, "sleep", interrupt)
    try:
        assert next(first)["message"] == "saved"
        assert next(second)["message"] == "saved"
        ServiceLogCollector(root).handler("a", "stdout", "live")
        assert next(second)["message"] == "live"
        assert next(first)["message"] == "live"
    finally:
        first.close()
        second.close()
