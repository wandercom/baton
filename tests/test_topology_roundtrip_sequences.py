"""Offline topology edits and save/load sequences."""

from __future__ import annotations

import json
import random

import pytest

from baton import config, mcp_server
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
