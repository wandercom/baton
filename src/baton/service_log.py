"""System-controlled service log capture.

Captures service stdout/stderr, structures with severity and node attribution,
persists to .baton/service_logs.jsonl for audit trail. Scans for taint
fingerprints in log output.
"""

from __future__ import annotations

import codecs
import hashlib
import io
import json
import os
import re
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from baton.state import BATON_DIR, append_jsonl, read_jsonl

LOGS_FILE = "service_logs.jsonl"

# Severity levels (syslog-compatible ordering)
SEVERITIES = ("debug", "info", "warning", "error", "critical")

# Patterns to detect severity in log lines
_SEVERITY_PATTERNS = [
    (re.compile(r"\b(CRITICAL|FATAL)\b", re.IGNORECASE), "critical"),
    (re.compile(r"\bERROR\b", re.IGNORECASE), "error"),
    (re.compile(r"\b(WARNING|WARN)\b", re.IGNORECASE), "warning"),
    (re.compile(r"\bDEBUG\b", re.IGNORECASE), "debug"),
    (re.compile(r"\bINFO\b", re.IGNORECASE), "info"),
]


def parse_severity(line: str) -> str:
    """Extract severity level from a log line.

    Scans for common log level patterns (ERROR, WARNING, DEBUG, etc.).
    Defaults to "info" for stdout, "error" for stderr if no pattern found.
    """
    for pattern, level in _SEVERITY_PATTERNS:
        if pattern.search(line):
            return level
    return ""  # caller decides default based on stream


def _matches_filters(
    record: dict,
    node: str | None = None,
    severity: str | None = None,
) -> bool:
    """Return whether a structured log record matches CLI filters."""
    if node and record.get("node_name") != node:
        return False
    if severity and severity in SEVERITIES:
        minimum = SEVERITIES.index(severity)
        return SEVERITIES.index(record.get("severity", "info")) >= minimum
    return True


class ServiceLogCollector:
    """Captures and structures service log output.

    Provides a callback for ProcessManager that structures each line
    with node attribution, severity, timestamp, and stream source.
    Persists to .baton/service_logs.jsonl.
    """

    def __init__(self, project_dir: Path, taint_scanner=None):
        self._project_dir = project_dir
        self._taint_scanner = taint_scanner
        self._buffer: list[dict] = []
        self._buffer_max = 10000

    def handler(self, node_name: str, stream: str, line: str) -> None:
        """Log handler callback for ProcessManager.

        Args:
            node_name: Which node produced this line
            stream: "stdout" or "stderr"
            line: The log line text
        """
        severity = parse_severity(line)
        if not severity:
            severity = "error" if stream == "stderr" else "info"

        entry = {
            "node_name": node_name,
            "stream": stream,
            "severity": severity,
            "message": line,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        self._buffer.append(entry)
        if len(self._buffer) > self._buffer_max:
            self._buffer = self._buffer[-self._buffer_max:]

        append_jsonl(self._project_dir, LOGS_FILE, entry)

        # Taint scan log output for canary fingerprints
        if self._taint_scanner:
            self._taint_scanner.scan(
                line.encode("utf-8"), node_name, "log",
            )

    def query(
        self,
        node: str | None = None,
        severity: str | None = None,
        last_n: int = 100,
    ) -> list[dict]:
        """Query in-memory log buffer."""
        results = list(self._buffer)
        if node:
            results = [e for e in results if e.get("node_name") == node]
        if severity:
            sev_idx = SEVERITIES.index(severity) if severity in SEVERITIES else 0
            results = [
                e for e in results
                if SEVERITIES.index(e.get("severity", "info")) >= sev_idx
            ]
        return results[-last_n:]

    @staticmethod
    def load_history(
        project_dir: str | Path,
        node: str | None = None,
        severity: str | None = None,
        last_n: int | None = None,
    ) -> list[dict]:
        """Read from .baton/service_logs.jsonl."""
        records = read_jsonl(project_dir, LOGS_FILE, last_n=last_n)
        return [
            record for record in records
            if _matches_filters(record, node=node, severity=severity)
        ]

    @staticmethod
    def follow_history(
        project_dir: str | Path,
        node: str | None = None,
        severity: str | None = None,
        last_n: int | None = 50,
        poll_interval: float = 0.2,
    ) -> Iterator[dict]:
        """Yield recent records, then wait for and yield newly appended records."""
        path = Path(project_dir) / BATON_DIR / LOGS_FILE
        snapshot = _history_snapshot(path)

        def records() -> Iterator[dict]:
            for line in _follow_lines(path, snapshot, last_n, poll_interval):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if _matches_filters(record, node=node, severity=severity):
                    yield record

        return records()


def _prefix_chunks(stream: BinaryIO, size: int) -> Iterator[bytes]:
    """Read only up to the startup boundary, even if the writer keeps appending."""
    while size:
        data = stream.read(min(size, io.DEFAULT_BUFFER_SIZE))
        if not data:
            break
        size -= len(data)
        yield data


def _history_snapshot(path: Path) -> tuple[os.stat_result, bytes] | None:
    """Fingerprint the saved prefix without retaining the entire log in memory."""
    try:
        with open(path, "rb") as stream:
            snapshot = os.fstat(stream.fileno())
            digest = hashlib.sha256()
            for data in _prefix_chunks(stream, snapshot.st_size):
                digest.update(data)
            return snapshot, digest.digest()
    except FileNotFoundError:
        return None


def _follow_lines(
    path: Path,
    snapshot: tuple[os.stat_result, bytes] | None,
    last_n: int | None,
    poll_interval: float,
) -> Iterator[str]:
    """Limit complete saved lines, then stream all lines completed later."""
    while True:
        try:
            log_file = open(path)
            break
        except FileNotFoundError:
            snapshot = None
            time.sleep(poll_interval)

    with log_file:
        # Read byte counts against the snapshot, but keep the text stream's
        # encoding and decoder state across the boundary and temporary EOFs.
        decoder = codecs.getincrementaldecoder(log_file.encoding)(log_file.errors)
        pending: list[str] = []
        ended_cr = False

        def complete_lines(data: bytes) -> list[str]:
            nonlocal ended_cr
            text = decoder.decode(data)
            if not text:
                return []
            # A bare CR completes a line immediately. A later LF belongs to it.
            if ended_cr:
                text = text.removeprefix("\n")
            ended_cr = text.endswith("\r")
            lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            pending.append(lines[0])
            if len(lines) == 1:
                return []
            lines[0] = "".join(pending)
            pending.clear()
            pending.append(lines.pop())
            return lines

        history: list[str] = []
        if snapshot is not None:
            saved, expected = snapshot
            current = os.fstat(log_file.fileno())
            if os.path.samestat(saved, current) and current.st_size >= saved.st_size:
                digest = hashlib.sha256()
                for data in _prefix_chunks(log_file.buffer, saved.st_size):
                    digest.update(data)
                    lines = complete_lines(data)
                    if last_n != 0:
                        history.extend(lines)

                # A truncate and rewrite can preserve both inode and size.
                # Discard even partial characters and replay the new file as live.
                if digest.digest() != expected:
                    log_file.buffer.seek(0)
                    decoder.reset()
                    pending.clear()
                    ended_cr = False
                    history.clear()

        if last_n:
            history = history[-last_n:]
        yield from history
        history.clear()

        while True:
            data = log_file.buffer.read1(io.DEFAULT_BUFFER_SIZE)
            if data:
                yield from complete_lines(data)
            else:
                time.sleep(poll_interval)
