"""Offline state transitions observed through persistence and local status."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from baton.cli import _cmd_status
from baton.config import save_circuit
from baton.schemas import AdapterState, CircuitState, CollapseLevel, NodeStatus
from baton.state import BATON_DIR, STATE_FILE, load_state, save_state


def _interrupt(data, fp, **kwargs):
    fp.write("{")
    raise InterruptedError("interrupted state save")


def _initial_state() -> CircuitState:
    return CircuitState(
        circuit_name="test",
        collapse_level=CollapseLevel.PARTIAL,
        live_nodes=["api"],
        adapters={
            "api": AdapterState(
                node_name="api", adapter_pid=1234, status=NodeStatus.ACTIVE
            )
        },
    )


def _assert_status(project_dir: Path, capsys, status: str):
    assert _cmd_status(argparse.Namespace(dir=project_dir, remote=None)) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "State:   partial" in lines
    assert "Live:    api" in lines
    rows = [line.split() for line in lines if line.strip().startswith("api ")]
    assert ["api", "9080", "http", status, "unknown"] in rows


@pytest.mark.parametrize("use_alias", [False, True])
def test_save_through_parent_directory(tmp_path: Path, use_alias: bool):
    real = tmp_path / "real"
    child = real / "child"
    child.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(child, target_is_directory=True)
    project_dir = str((alias if use_alias else child) / "..")

    state = CircuitState(circuit_name="test", owner_pid=1)
    save_state(state, real)
    assert not (tmp_path / BATON_DIR).exists()

    state.owner_pid = 2
    assert save_state(state, project_dir) is None
    assert load_state(project_dir) == state
    assert load_state(real) == state
    assert not (tmp_path / BATON_DIR).exists()


@pytest.mark.parametrize("cwd_bytes", [500, 1005])
def test_relative_save_in_deep_directory(tmp_path: Path, monkeypatch, cwd_bytes: int):
    root = tmp_path.resolve()
    while cwd_bytes - len(bytes(root)) > 201:
        root /= "d" * 100
    root /= "d" * (cwd_bytes - len(bytes(root)) - 1)
    root.mkdir(parents=True)
    monkeypatch.chdir(root)
    assert len(bytes(Path.cwd())) == cwd_bytes

    # Seed directly so the first save cannot mask a replacement failure.
    original = CircuitState(circuit_name="test", owner_pid=1)
    Path(BATON_DIR).mkdir()
    (Path(BATON_DIR) / STATE_FILE).write_text(original.model_dump_json())
    assert load_state(".") == original

    replacement = CircuitState(circuit_name="test", owner_pid=2)
    assert save_state(replacement, ".") is None
    assert load_state(".") == replacement


def test_save_through_state_symlink(tmp_path: Path):
    real = tmp_path / "real"
    alias = tmp_path / "alias"
    save_state(CircuitState(circuit_name="test", owner_pid=1), real)
    link = alias / BATON_DIR / STATE_FILE
    link.parent.mkdir(parents=True)
    link.symlink_to("../../real/.baton/state.json")

    replacement = CircuitState(circuit_name="test", owner_pid=2)
    assert save_state(replacement, alias) is None
    assert link.is_symlink()
    assert load_state(alias) == replacement
    assert load_state(real) == replacement


def test_interrupted_replacement(project_dir: Path, sample_circuit, capsys):
    save_circuit(sample_circuit, project_dir)
    committed = _initial_state()
    save_state(committed, project_dir)
    path = project_dir / BATON_DIR / STATE_FILE
    before = path.read_bytes()

    replacement = committed.model_copy(deep=True)
    replacement.adapters["api"].status = NodeStatus.FAULTED
    replacement.adapters["api"].consecutive_failures = 1
    with patch("baton.state.json.dump", _interrupt):
        with pytest.raises(InterruptedError, match="interrupted state save"):
            save_state(replacement, project_dir)

    assert path.read_bytes() == before
    assert json.loads(before) == committed.model_dump(mode="json")
    assert load_state(project_dir) == committed
    _assert_status(project_dir, capsys, "active")


def _run_sequence(project_dir: Path, sample_circuit, capsys, actions: list[str]):
    project_dir.mkdir()
    save_circuit(sample_circuit, project_dir)
    current = _initial_state()
    save_state(current, project_dir)
    path = project_dir / BATON_DIR / STATE_FILE

    # Keep the expected transitions and retry counts separate from the models
    # used for writes. An interrupted attempt advances neither ledger.
    transitions = ["active"]
    retries = [0]
    pending = None
    observations = []
    for step, action in enumerate(actions):
        candidate = current.model_copy(deep=True)
        adapter = candidate.adapters["api"]
        if action in ("fault", "interrupt"):
            adapter.status = NodeStatus.FAULTED
            adapter.consecutive_failures += 1
        elif action == "recover":
            adapter.status = NodeStatus.ACTIVE
            adapter.consecutive_failures = 0
        elif action == "drain":
            adapter.status = NodeStatus.DRAINING

        if action == "retry" and pending is not None:
            # Retry the exact record that failed before any later commit.
            save_state(pending, project_dir)
            transitions.append("faulted")
            retries.append(retries[-1] + 1)
            pending = None
        elif action == "interrupt":
            before = path.read_bytes()
            with patch("baton.state.json.dump", _interrupt):
                with pytest.raises(InterruptedError, match="interrupted state save"):
                    save_state(candidate, project_dir)
            assert path.read_bytes() == before, (step, action)
            pending = candidate
        elif action not in ("inspect", "retry"):
            pending = None
            save_state(candidate, project_dir)
            transitions.append(
                {"fault": "faulted", "recover": "active", "drain": "draining"}[action]
            )
            if action == "recover":
                retries.append(0)
            else:
                retries.append(retries[-1] + int(action == "fault"))

        current = load_state(project_dir)
        assert current is not None
        expected = _initial_state().model_dump(mode="json")
        expected["adapters"]["api"].update(
            status=transitions[-1], consecutive_failures=retries[-1]
        )
        record = json.loads(path.read_bytes())
        assert record == expected, (step, action)
        assert current.model_dump(mode="json") == expected, (step, action)
        _assert_status(project_dir, capsys, transitions[-1])
        observations.append(record)
    return observations


@pytest.mark.parametrize("seed", range(10))
def test_offline_state_sequence(seed: int, project_dir: Path, sample_circuit, capsys):
    actions = random.Random(seed).choices(
        ["fault", "recover", "drain", "interrupt", "retry", "inspect"],
        weights=[25, 15, 10, 25, 15, 10],
        k=50,
    )
    first = _run_sequence(project_dir / "first", sample_circuit, capsys, actions)
    replay = _run_sequence(project_dir / "replay", sample_circuit, capsys, actions)
    assert replay == first
