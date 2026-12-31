"""Regression tests for saved and live service logs across collector restarts."""

from __future__ import annotations

import builtins
import io
import json
import locale
import random
from pathlib import Path

import pytest

from baton import service_log as service_log_module
from baton.cli import main
from baton.service_log import LOGS_FILE, ServiceLogCollector

LEVELS = ("debug", "info", "warning", "error", "critical")


@pytest.fixture
def log_path(baton_dir: Path) -> Path:
    return baton_dir / LOGS_FILE


def _poll(monkeypatch, actions):
    pending = iter(actions)

    def sleep(_interval):
        action = next(pending, None)
        if action is None:
            raise KeyboardInterrupt
        action()

    monkeypatch.setattr(service_log_module.time, "sleep", sleep)


def _idle():
    pass


def _follow(project_dir, monkeypatch, actions, **filters):
    """Group messages by poll, including the initial and any idle reads."""
    batches = [[]]

    def advance(action):
        batches.append([])
        action()

    _poll(monkeypatch, (lambda action=action: advance(action) for action in actions))
    with pytest.raises(KeyboardInterrupt):
        for record in ServiceLogCollector.follow_history(project_dir, **filters):
            batches[-1].append(record["message"])
    assert len(batches) == len(actions) + 1
    return batches


def _cli(project_dir, monkeypatch, capsys, last, actions):
    _poll(monkeypatch, actions)
    status = main([
        "logs", "-f", "--node", "a", "--level", "error",
        "--last", str(last), "--dir", str(project_dir),
    ])
    captured = capsys.readouterr()
    assert captured.err == ""
    assert status == 130
    return [
        line.split("] ", 3)[3]
        for line in captured.out.splitlines() if line.startswith("[")
    ]


def _append_before_read(monkeypatch, log_path, append, read_sizes=None):
    """Allow size checks and seeks, then append just before reading log data."""
    original = builtins.open
    fired = False

    class Reader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def __iter__(self):
            return self

        def __next__(self):
            before_read()
            return next(self.stream)

        def read(self, size=-1):
            before_read()
            if read_sizes is not None:
                read_sizes.append(size)
            return self.stream.read(size)

        @property
        def buffer(self):
            return Reader(self.stream.buffer)

        def __getattr__(self, name):
            if name in ("read", "read1", "readline", "readlines", "readinto"):
                before_read()
            return getattr(self.stream, name)

    def before_read():
        nonlocal fired
        if not fired:
            fired = True
            append()

    def open_log(file, mode="r", *args, **kwargs):
        stream = original(file, mode, *args, **kwargs)
        if "r" in mode and file in (log_path, str(log_path)):
            return Reader(stream)
        return stream

    monkeypatch.setattr(builtins, "open", open_log)
    monkeypatch.setattr(io, "open", open_log)


def _default_encoding(monkeypatch, log_path, encoding):
    """Simulate default text opens for this file, respecting explicit encodings."""
    original = builtins.open

    def open_log(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if file == log_path or file == str(log_path):
            if "b" not in mode and encoding in (None, "locale"):
                encoding = locale.getencoding()
        return original(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(locale, "getencoding", lambda: encoding)
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: encoding)
    monkeypatch.setattr(builtins, "open", open_log)
    monkeypatch.setattr(io, "open", open_log)


def test_cli_zero_history_after_collector_restart(project_dir, monkeypatch, capsys):
    ServiceLogCollector(project_dir).handler("a", "stderr", "old")

    def restart():
        ServiceLogCollector(project_dir).handler("a", "stderr", "fresh")

    assert _cli(project_dir, monkeypatch, capsys, 0, [restart]) == ["fresh"]


@pytest.mark.parametrize("seed", range(10))
def test_follow_successive_collectors(project_dir, monkeypatch, seed):
    rng = random.Random(seed)
    node = rng.choice(("a", "b"))
    minimum = seed % len(LEVELS)
    ServiceLogCollector(project_dir).handler(node, "stderr", "FATAL saved")
    expected = [[]]
    actions = []

    def write(batch):
        collector = ServiceLogCollector(project_dir)
        for name, level, message in batch:
            collector.handler(name, "stderr" if level >= 3 else "stdout", message)

    for index in range(5):
        batch = [
            (name, level, f"{severity.upper()} {name} {index}")
            for name in ("a", "b")
            for level, severity in enumerate(LEVELS)
        ]
        batch.append((node, 4, "FATAL repeat"))
        rng.shuffle(batch)
        actions.extend([lambda batch=batch: write(batch), _idle])
        expected.append([
            message for name, level, message in batch
            if name == node and level >= minimum
        ])
        expected.append([])

    assert _follow(
        project_dir, monkeypatch, actions, node=node,
        severity=LEVELS[minimum], last_n=0,
    ) == expected


@pytest.mark.parametrize(("filters", "expected"), [
    ({"node": "a"}, ["ready", "WARN retry"]),
    ({"severity": "warning"}, ["failed", "WARN retry"]),
    ({"node": "a", "severity": "warning"}, ["WARN retry"]),
])
def test_zero_history_filters(project_dir, monkeypatch, filters, expected):
    ServiceLogCollector(project_dir).handler("a", "stderr", "FATAL old")

    def append():
        collector = ServiceLogCollector(project_dir)
        collector.handler("a", "stdout", "ready")
        collector.handler("b", "stderr", "failed")
        collector.handler("a", "stdout", "WARN retry")

    assert _follow(project_dir, monkeypatch, [append], last_n=0, **filters) == [
        [], expected,
    ]


def _two_collectors(project_dir):
    for message in ("first", "second"):
        ServiceLogCollector(project_dir).handler("a", "stderr", message)


@pytest.mark.parametrize("placeholder", [None, "file", "dangling", "loop"])
def test_cli_waits_for_log_directory(project_dir, monkeypatch, capsys, placeholder):
    baton_path = project_dir / ".baton"
    if placeholder == "file":
        baton_path.touch()
    elif placeholder == "dangling":
        baton_path.symlink_to("missing")
    elif placeholder == "loop":
        baton_path.symlink_to(".baton")

    def start_collector():
        if placeholder:
            baton_path.rename(project_dir / "placeholder")
        ServiceLogCollector(project_dir).handler("a", "stderr", "first")

    assert _cli(project_dir, monkeypatch, capsys, 1, [start_collector]) == ["first"]


def test_missing_log_has_no_saved_lines(project_dir, monkeypatch):
    assert _follow(
        project_dir, monkeypatch, [lambda: _two_collectors(project_dir), _idle],
        node="a", severity="error", last_n=1,
    ) == [[], ["first", "second"], []]


def test_saved_limit_precedes_node_filter(project_dir, log_path, monkeypatch):
    collector = ServiceLogCollector(project_dir)
    collector.handler("a", "stderr", "older")
    collector.handler("a", "stderr", "recent")
    collector.handler("b", "stderr", "other")
    _append_before_read(monkeypatch, log_path, lambda: _two_collectors(project_dir))
    assert _follow(project_dir, monkeypatch, [_idle], node="a", last_n=2) == [
        ["recent", "first", "second"], [],
    ]


@pytest.mark.parametrize("last_n", [0, 2])
def test_large_snapshot_reads_in_chunks(project_dir, log_path, monkeypatch, last_n):
    # Put CR and LF in different chunks, with a saved line on each side.
    saved = b'{"message": "saved"}\r'
    with log_path.open("wb") as stream:
        stream.write(b'{"message": "old"}\n' * 100000)
        padding = (-(stream.tell() + len(saved))) % 65536
        stream.write(b" " * padding + saved + b'\n{"message": "recent"}\n')

    read_sizes = []
    _append_before_read(
        monkeypatch, log_path, lambda: _two_collectors(project_dir), read_sizes,
    )
    expected = ["saved", "recent"] if last_n else []
    assert _follow(project_dir, monkeypatch, [_idle], last_n=last_n) == [
        expected + ["first", "second"], [],
    ]
    assert read_sizes
    assert all(0 < size <= 65536 for size in read_sizes)


def test_saved_blank_consumes_history_slot(project_dir, log_path, monkeypatch):
    ServiceLogCollector(project_dir).handler("a", "stderr", "older")
    with log_path.open("a") as stream:
        stream.write("  \n")
    assert _follow(project_dir, monkeypatch, [], last_n=1) == [[]]


def test_partial_record_does_not_consume_saved_slot(project_dir, log_path, monkeypatch):
    ServiceLogCollector(project_dir).handler("a", "stderr", "saved")
    with log_path.open("a") as stream:
        stream.write('{"message": "live"')

    def finish():
        with log_path.open("a") as stream:
            stream.write("}\n")

    assert _follow(project_dir, monkeypatch, [finish, _idle], last_n=1) == [
        ["saved"], ["live"], [],
    ]


def test_split_utf8_waits_for_newline(project_dir, log_path, monkeypatch):
    _default_encoding(monkeypatch, log_path, "utf-8")
    ServiceLogCollector(project_dir).handler("a", "stderr", "old")
    payload = json.dumps({"message": "café"}, ensure_ascii=False).encode("utf-8")
    split = payload.index(b"\xc3") + 1

    def append(data):
        with log_path.open("ab") as stream:
            stream.write(data)

    append(payload[:split])
    actions = [_idle, lambda: append(payload[split:]), lambda: append(b"\n"), _idle]
    assert _follow(project_dir, monkeypatch, actions, last_n=0) == [
        [], [], [], ["café"], [],
    ]


@pytest.mark.parametrize("ending", [b"\r", b"\r\n", b"\n"])
@pytest.mark.parametrize("last_n", [1, 0])
def test_saved_line_endings(project_dir, log_path, monkeypatch, ending, last_n):
    log_path.write_bytes(b'{"message": "saved"}' + ending)

    def append():
        ServiceLogCollector(project_dir).handler("a", "stderr", "new")

    _append_before_read(monkeypatch, log_path, append)
    expected = ["saved", "new"] if last_n else ["new"]
    assert _follow(project_dir, monkeypatch, [_idle], last_n=last_n) == [expected, []]


@pytest.mark.parametrize("ending", [b"\r", b"\r\n", b"\n"])
def test_live_line_endings(project_dir, log_path, monkeypatch, ending):
    log_path.touch()

    def append():
        with log_path.open("ab") as stream:
            stream.write(b'{"message": "one"}' + ending + b'{"message": "two"}' + ending)

    assert _follow(project_dir, monkeypatch, [append, _idle], last_n=0) == [
        [], ["one", "two"], [],
    ]


@pytest.fixture(params=[("iso-8859-1", b"\xa0\n"), ("utf-8", b"\xc2\xa0\n")])
def append_blank_and_after(request, project_dir, log_path, monkeypatch):
    encoding, blank = request.param
    _default_encoding(monkeypatch, log_path, encoding)
    log_path.touch()

    def append():
        with open(log_path, "a") as stream:
            stream.write("\u00a0\n")
        assert log_path.read_bytes() == blank
        ServiceLogCollector(project_dir).handler("a", "stderr", "after")

    return append


def test_cli_live_blank(project_dir, monkeypatch, capsys, append_blank_and_after):
    assert _cli(project_dir, monkeypatch, capsys, 0, [append_blank_and_after]) == ["after"]


def test_cli_restart_after_blank(project_dir, monkeypatch, capsys, append_blank_and_after):
    assert _cli(project_dir, monkeypatch, capsys, 0, [append_blank_and_after]) == ["after"]

    def restart():
        ServiceLogCollector(project_dir).handler("a", "stderr", "next")

    assert _cli(project_dir, monkeypatch, capsys, 0, [restart]) == ["next"]


def test_cli_saved_blank(
    project_dir, log_path, monkeypatch, capsys, append_blank_and_after,
):
    append_blank_and_after()

    def append():
        collector = ServiceLogCollector(project_dir)
        collector.handler("a", "stderr", "next")
        collector.handler("a", "stderr", "final")

    _append_before_read(monkeypatch, log_path, append)
    assert _cli(project_dir, monkeypatch, capsys, 2, []) == ["after", "next", "final"]
