"""Regression tests for inspecting a draft without changing the default topology."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

from baton.circuit import add_edge, has_cycle, remove_edge, topological_sort
from baton.config import load_circuit, save_circuit
from baton.mcp_server import show_topology
from baton.schemas import CircuitSpec, EdgeSpec, NodeSpec


NODES = ["thread", "swatch", "pattern", "floss", "sample", "motif"]
CHAINS = [
    ("thread", "swatch", "match"),
    ("swatch", "pattern", ""),
    ("floss", "sample", "match"),
    ("sample", "motif", ""),
]
SHORTCUT = ("thread", "pattern", "")


@pytest.fixture(params=["configured", "cwd"])
def drafts(request, project_dir, monkeypatch):
    default = project_dir / "default"
    other = project_dir / "other"
    expected = {default: [*CHAINS, SHORTCUT], other: list(CHAINS)}
    for path, edges in expected.items():
        path.mkdir()
        spec = CircuitSpec(
            name=path.name,
            nodes=[NodeSpec(name=name, port=9001 + i) for i, name in enumerate(NODES)],
            edges=[EdgeSpec(source=s, target=t, label=label) for s, t, label in edges],
        )
        save_circuit(spec, path)

    # Register restoration even if the variable was absent before the test.
    monkeypatch.setenv("BATON_PROJECT_DIR", str(default))
    if request.param == "cwd":
        monkeypatch.delenv("BATON_PROJECT_DIR")
        monkeypatch.chdir(default)
    else:
        monkeypatch.chdir(project_dir)
    return default, other, expected


def _check_spec(spec, edges):
    assert [node.name for node in spec.nodes] == NODES
    assert [(e.source, e.target, e.label) for e in spec.edges] == edges
    assert not has_cycle(spec)
    order = topological_sort(spec)
    assert sorted(order) == sorted(NODES)
    for source, target, _ in edges:
        assert order.index(source) < order.index(target)


def _check_views(drafts):
    default, other, expected = drafts
    setting = os.environ.get("BATON_PROJECT_DIR")
    cwd = Path.cwd()
    explicit = json.loads(show_topology(project_dir=str(other)))
    implicit = json.loads(show_topology())
    for path, view in [(other, explicit), (default, implicit)]:
        assert view["edges"] == [
            {"source": source, "target": target, **({"label": label} if label else {})}
            for source, target, label in expected[path]
        ]
        assert view["name"] == path.name
        assert [node["name"] for node in view["nodes"]] == NODES
        _check_spec(load_circuit(path), expected[path])
    assert os.environ.get("BATON_PROJECT_DIR") == setting
    assert Path.cwd() == cwd


def test_explicit_inspection_preserves_default(drafts):
    _check_views(drafts)


@pytest.mark.parametrize("seed", range(10))
def test_saved_and_discarded_edits(drafts, seed):
    default, other, expected = drafts
    rng = random.Random(seed)
    for origin, destination in [(default, other), (other, default)]:
        # Move the shortcut between drafts, checking each intermediate save.
        spec = remove_edge(load_circuit(origin), "thread", "pattern")
        expected[origin].remove(SHORTCUT)
        save_circuit(spec, origin)
        _check_views(drafts)

        spec = add_edge(load_circuit(destination), *SHORTCUT)
        expected[destination].append(SHORTCUT)
        save_circuit(spec, destination)
        _check_views(drafts)

        # Reinsert a chain edge at the end, preserving its label.
        path = rng.choice([origin, destination])
        edge = rng.choice(CHAINS)
        source, target, label = edge
        spec = remove_edge(load_circuit(path), source, target)
        expected[path].remove(edge)
        save_circuit(spec, path)
        _check_views(drafts)

        spec = add_edge(load_circuit(path), source, target, label)
        expected[path].append(edge)
        save_circuit(spec, path)
        _check_views(drafts)

        with pytest.raises(ValueError, match="already exists"):
            add_edge(spec, source, target, label)
        _check_spec(spec, expected[path])
        _check_views(drafts)

        unsaved = remove_edge(spec, source, target)
        _check_spec(unsaved, expected[path][:-1])
        _check_spec(spec, expected[path])
        _check_views(drafts)
        _check_spec(load_circuit(path), expected[path])
        _check_views(drafts)


@pytest.mark.parametrize(
    "edit,source,target,error",
    [
        (add_edge, "thread", "swatch", "already exists"),
        (add_edge, "missing", "pattern", "Source node 'missing' not found"),
        (add_edge, "thread", "missing", "Target node 'missing' not found"),
        (add_edge, "thread", "thread", "Self-loop not allowed"),
        (remove_edge, "floss", "motif", "Edge floss -> motif not found"),
    ],
)
def test_rejected_edit_preserves_drafts(drafts, edit, source, target, error):
    default, other, expected = drafts
    for path in (default, other):
        spec = load_circuit(path)
        with pytest.raises(ValueError, match=error):
            edit(spec, source, target)
        _check_spec(spec, expected[path])
        _check_views(drafts)
