"""System-controlled service log capture.

Captures service stdout/stderr, structures with severity and node attribution,
persists to .baton/service_logs.jsonl for audit trail. Scans for taint
fingerprints in log output.
"""

from __future__ import annotations

import codecs
import errno
import json
import re
import time
from collections import deque
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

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
        # Take the snapshot before the iterator can wait or read ahead.
        try:
            history_size = path.stat().st_size
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise
            history_size = 0
        return _follow_records(path, history_size, last_n, poll_interval, node, severity)


def _follow_records(
    path: Path,
    history_size: int,
    last_n: int | None,
    poll_interval: float,
    node: str | None,
    severity: str | None,
) -> Iterator[dict]:
    while not path.exists():
        time.sleep(poll_interval)

    with open(path) as log_file:
        # Share decoder and line state across chunks and the history boundary.
        decoder = codecs.getincrementaldecoder(log_file.encoding)()
        pending: list[str] = []
        after_cr = False

        def read_lines(remaining: int | None) -> Iterator[str]:
            nonlocal after_cr
            while remaining is None or remaining > 0:
                size = 65536 if remaining is None else min(remaining, 65536)
                data = log_file.buffer.read(size)
                if not data:
                    if remaining is not None:
                        return
                    time.sleep(poll_interval)
                    continue
                if remaining is not None:
                    remaining -= len(data)

                text = decoder.decode(data)
                if not text:
                    continue
                # A bare CR completes a line even if its LF arrives later.
                if after_cr and text.startswith("\n"):
                    text = text[1:]
                after_cr = text.endswith("\r")
                lines = re.split(r"\r\n?|\n", text)
                tail = lines.pop()
                if lines and pending:
                    lines[0] = "".join(pending) + lines[0]
                    pending.clear()
                if tail:
                    pending.append(tail)
                yield from lines

        def selected_lines() -> Iterator[str]:
            saved = read_lines(history_size)
            if last_n is None:
                yield from saved
            elif last_n < 0:
                # Match read_jsonl's lines[-last_n:] for negative limits.
                for index, line in enumerate(saved):
                    if index >= -last_n:
                        yield line
            else:
                yield from deque(saved, maxlen=min(last_n, history_size))
            yield from read_lines(None)

        for line in selected_lines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if _matches_filters(record, node=node, severity=severity):
                yield record
