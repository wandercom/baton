"""Offline topology edits and save/load sequences."""

from __future__ import annotations

import json
import os
import random
import stat
from pathlib import Path

import pytest

from baton import cli, config, mcp_server
from baton.circuit import add_edge, add_node, remove_edge, remove_node
from baton.config import load_circuit, save_circuit
from baton.dashboard_server import DashboardServer
from baton.schemas import CircuitSpec, CircuitState, EdgeSpec, NodeSpec


@pytest.fixture
def board():
    return CircuitSpec(
        name="fork",
        nodes=[
            NodeSpec(name=name, port=9001 + i)
            for i, name in enumerate(["root", "left", "right", "end"])
        ],
        edges=[
            EdgeSpec(source="root", target="left", label="route"),
            EdgeSpec(source="root", target="right"),
            EdgeSpec(source="left", target="end"),
            EdgeSpec(source="right", target="end"),
        ],
    )


def _topology(spec):
    return (
        [node.name for node in spec.nodes],
        [(edge.source, edge.target, edge.label) for edge in spec.edges],
    )


def _check_views(spec, expected, monkeypatch):
    assert _topology(spec) == expected
    names, edges = expected
    server = DashboardServer(adapters={}, state=CircuitState(), circuit=spec)
    dashboard = json.loads(server._handle_topology())
    with monkeypatch.context() as patch:
        patch.setattr(mcp_server, "_load_spec", lambda project_dir: spec)
        topology = json.loads(mcp_server.show_topology())

    for view in (dashboard, topology):
        assert [node["name"] for node in view["nodes"]] == names
    assert dashboard["edges"] == [
        {"source": s, "target": t, "label": label} for s, t, label in edges
    ]
    assert topology["edges"] == [
        {"source": s, "target": t, **({"label": label} if label else {})}
        for s, t, label in edges
    ]


def _rename(spec, old, new):
    names = {old: new}
    return spec.model_copy(update={
        "nodes": [
            node.model_copy(update={"name": names.get(node.name, node.name)})
            for node in spec.nodes
        ],
        "edges": [
            edge.model_copy(update={
                "source": names.get(edge.source, edge.source),
                "target": names.get(edge.target, edge.target),
            })
            for edge in spec.edges
        ],
    })


def test_interrupted_repeat_save(board, project_dir, monkeypatch):
    save_circuit(board, project_dir)
    path = project_dir / config.CONFIG_FILENAME
    before = path.read_bytes()

    def fail_dump(*args, **kwargs):
        raise OSError("interrupted save")

    with monkeypatch.context() as patch:
        patch.setattr(config.yaml, "dump", fail_dump)
        with pytest.raises(OSError, match="interrupted save"):
            save_circuit(board, project_dir)

    loaded = load_circuit(project_dir)
    assert path.read_bytes() == before
    assert loaded == board


def test_save_through_symlink(board, project_dir):
    target = project_dir / "shared.yaml"
    target.write_text("")
    path = project_dir / config.CONFIG_FILENAME
    path.symlink_to(target.name)
    save_circuit(board, project_dir)
    assert path.is_symlink()
    assert load_circuit(project_dir) == board


@pytest.mark.parametrize("target", ["shared.yaml", "shared.yaml/"])
def test_init_through_dangling_symlink(project_dir, monkeypatch, target):
    monkeypatch.chdir(project_dir)
    os.symlink(target, "baton.yaml")

    result = cli.main(["init", ".", "--name", "replacement"])

    assert os.readlink("baton.yaml") == target
    if target.endswith("/"):
        assert result == 1
        assert not Path("shared.yaml").exists()
        with pytest.raises(FileNotFoundError):
            load_circuit(".")
    else:
        assert result == 0
        assert load_circuit(".") == CircuitSpec(name="replacement")


@pytest.mark.parametrize("directory_exists", [False, True])
def test_save_through_symlink_with_parent_step(project_dir, directory_exists):
    target = project_dir / "shared.yaml"
    target.write_bytes(b"name: original\n")
    path = project_dir / config.CONFIG_FILENAME
    path.symlink_to("missing/../shared.yaml")
    replacement = CircuitSpec(name="replacement")

    if directory_exists:
        (project_dir / "missing").mkdir()
        save_circuit(replacement, project_dir)
        assert load_circuit(project_dir) == replacement
    else:
        with pytest.raises(FileNotFoundError):
            save_circuit(replacement, project_dir)
        assert target.read_bytes() == b"name: original\n"
    assert path.readlink() == Path("missing/../shared.yaml")


def test_new_board_uses_default_mode(board, project_dir):
    reference = project_dir / "reference"
    reference.write_text("")
    path = project_dir / config.CONFIG_FILENAME
    save_circuit(board, project_dir)
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


def test_save_preserves_existing_mode(board, project_dir):
    path = project_dir / config.CONFIG_FILENAME
    save_circuit(board, project_dir)
    path.chmod(0o664)
    save_circuit(board, project_dir)
    assert stat.S_IMODE(path.stat().st_mode) == 0o664


def test_relative_save_keeps_short_relative_paths(board, project_dir, monkeypatch):
    monkeypatch.chdir(project_dir)
    replace = os.replace

    def check_paths(source, destination):
        assert not Path(source).is_absolute()
        assert len(str(source)) <= len(config.CONFIG_FILENAME)
        assert Path(destination) == Path(config.CONFIG_FILENAME)
        replace(source, destination)

    monkeypatch.setattr(os, "replace", check_paths)
    save_circuit(board, ".")
    assert load_circuit(".") == board


def test_cleanup_failure_preserves_save_error(board, project_dir, monkeypatch):
    def fail_dump(*args, **kwargs):
        raise OSError("interrupted save")

    def fail_cleanup(*args, **kwargs):
        raise OSError("cleanup failed")

    with monkeypatch.context() as patch:
        patch.setattr(config.yaml, "dump", fail_dump)
        patch.setattr(Path, "unlink", fail_cleanup)
        with pytest.raises(OSError, match="interrupted save") as error:
            save_circuit(board, project_dir)
    assert any("cleanup failed" in note for note in error.value.__notes__)


@pytest.mark.parametrize("seed", range(10))
def test_topology_roundtrip_sequence(seed, board, project_dir, monkeypatch):
    rng = random.Random(seed)
    spec = board
    actions = ["rename", "reorder", "label", "repeat", "invalid", "interrupt"]
    save_circuit(spec, project_dir)
    path = project_dir / config.CONFIG_FILENAME
    for step, action in enumerate(rng.choices(actions, weights=[3, 3, 4, 2, 2, 1], k=50)):
        names, edges = _topology(spec)
        if action == "rename":
            spec = _rename(spec, rng.choice(names), f"node-{step}")
        elif action == "reorder":
            spec = spec.model_copy(update={
                "nodes": spec.nodes[1:] + spec.nodes[:1],
                "edges": spec.edges[-1:] + spec.edges[:-1],
            })
        elif action == "label":
            source, target, label = next((e for e in edges if e[2]), rng.choice(edges))
            spec = remove_edge(spec, source, target)
            spec = add_edge(spec, source, target, "" if label else "route")
        elif action == "invalid":
            source, target, _ = rng.choice(edges)
            with pytest.raises(ValueError, match="already exists"):
                add_edge(spec, source, target)
            assert _topology(spec) == (names, edges)
        elif action == "interrupt":
            before = path.read_bytes()
            replacement = remove_node(spec, rng.choice(names))

            def fail_dump(*args, **kwargs):
                raise OSError("interrupted replacement")

            with monkeypatch.context() as patch:
                patch.setattr(config.yaml, "dump", fail_dump)
                with pytest.raises(OSError, match="interrupted replacement"):
                    save_circuit(replacement, project_dir)
            assert path.read_bytes() == before

        expected = _topology(spec)
        _check_views(spec, expected, monkeypatch)
        if action not in ("invalid", "interrupt"):
            save_circuit(spec, project_dir)
            if action == "repeat":
                save_circuit(spec, project_dir)
        spec = load_circuit(project_dir)
        _check_views(spec, expected, monkeypatch)


@pytest.mark.parametrize("edit, args, message", [
    (add_node, ("root",), "already exists"),
    (remove_node, ("missing",), "not found"),
    (add_edge, ("missing", "end"), "Source node"),
    (add_edge, ("root", "missing"), "Target node"),
    (add_edge, ("root", "left"), "already exists"),
    (remove_edge, ("root", "end"), "not found"),
])
def test_invalid_edit_preserves_board(edit, args, message, board, project_dir, monkeypatch):
    expected = _topology(board)
    save_circuit(board, project_dir)
    with pytest.raises(ValueError, match=message):
        edit(board, *args)
    _check_views(board, expected, monkeypatch)
    _check_views(load_circuit(project_dir), expected, monkeypatch)
