"""State persistence for Baton.

Manages the .baton/ directory: CircuitState as JSON, PID tracking.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
from contextlib import contextmanager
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


@contextmanager
def state_lock(project_dir: str | Path, *, startup: bool = False):
    """Serialize read-modify-replace across processes, including state file aliases.

    Startup may await listeners, so competing starts must fail without blocking
    their event loop. State transactions are synchronous and never span awaits.
    """
    if not Path(project_dir).is_dir():
        raise FileNotFoundError(f"No project directory at {project_dir}")
    path = ensure_baton_dir(project_dir) / STATE_FILE
    if path.is_symlink():
        path = path.resolve()
    lock = path.with_name(".boot" if startup else ".lock")
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (fcntl.LOCK_NB if startup else 0))
        yield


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


@contextmanager
def staged_circuit_spec(circuit: CircuitSpec, project_dir: str | Path):
    """Restore the previous dry-run snapshot if the accompanying state save fails."""
    previous = load_circuit_spec(project_dir)
    save_circuit_spec(circuit, project_dir)
    try:
        yield
    except BaseException:
        if previous is None:
            path = Path(project_dir) / BATON_DIR / CIRCUIT_FILE
            if path.is_symlink():
                path = path.resolve()
            path.unlink(missing_ok=True)
        else:
            save_circuit_spec(previous, project_dir)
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
