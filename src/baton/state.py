"""State persistence for Baton.

Manages the .baton/ directory: CircuitState as JSON, PID tracking.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from baton.schemas import CircuitSpec, CircuitState

BATON_DIR = ".baton"
STATE_FILE = "state.json"
CIRCUIT_FILE = "circuit.json"


def ensure_baton_dir(project_dir: str | Path) -> Path:
    """Create .baton/ directory if it doesn't exist. Return its path."""
    d = Path(project_dir) / BATON_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_state(state: CircuitState, project_dir: str | Path) -> None:
    """Save CircuitState to .baton/state.json."""
    path = ensure_baton_dir(project_dir) / STATE_FILE
    if path.is_symlink():
        path = path.resolve()

    # Preserve relative paths and keep the temporary name shorter than state.json.
    temp_path = path.with_name(f".{secrets.token_urlsafe(6)}")
    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state.model_dump(), f, indent=2)
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def load_state(project_dir: str | Path) -> CircuitState | None:
    """Load CircuitState from .baton/state.json. Returns None if not found."""
    path = Path(project_dir) / BATON_DIR / STATE_FILE
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return CircuitState(**data)


def save_circuit_spec(circuit: CircuitSpec, project_dir: str | Path) -> None:
    """Save the running CircuitSpec to .baton/circuit.json for dry-run comparison."""
    path = ensure_baton_dir(project_dir) / CIRCUIT_FILE
    if path.is_symlink():
        path = path.resolve()

    # Stage beside the target without expanding long relative paths or folding "..".
    # One dot and 11 URL-safe characters fit in the same space as circuit.json.
    temp_path = path.with_name(f".{secrets.token_urlsafe(8)}")
    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(circuit.model_dump(), f, indent=2)
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def load_circuit_spec(project_dir: str | Path) -> CircuitSpec | None:
    """Load the previously-applied CircuitSpec from .baton/circuit.json."""
    path = Path(project_dir) / BATON_DIR / CIRCUIT_FILE
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return CircuitSpec(**data)


def clear_state(project_dir: str | Path) -> None:
    """Remove state file."""
    path = Path(project_dir) / BATON_DIR / STATE_FILE
    if path.exists():
        path.unlink()


def append_jsonl(project_dir: str | Path, filename: str, data: dict) -> None:
    """Append one JSON line to .baton/<filename>."""
    d = ensure_baton_dir(project_dir)
    path = d / filename
    with open(path, "a") as f:
        f.write(json.dumps(data) + "\n")


def read_jsonl(
    project_dir: str | Path, filename: str, last_n: int | None = None
) -> list[dict]:
    """Read JSONL file, optionally last N lines."""
    if last_n == 0:
        return []
    path = Path(project_dir) / BATON_DIR / filename
    if not path.exists():
        return []
    with open(path) as f:
        lines = f.readlines()
    if last_n is not None:
        lines = lines[-last_n:]
    result = []
    for line in lines:
        line = line.strip()
        if line:
            result.append(json.loads(line))
    return result
