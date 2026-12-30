"""CLI regression coverage for interrupted edge edits."""

import random
from collections import UserDict

import pytest
import yaml

from baton.cli import main
from baton.config import _parse_circuit
from baton.schemas import EdgeSpec


BASE = {
    "name": "sample",
    "version": 1,
    "nodes": [{"name": "a", "port": 8101}, {"name": "b", "port": 8102}],
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "baton.yaml"
    path.write_text(yaml.safe_dump(BASE, sort_keys=False))
    return path


def run_edge(capsys, action, source, target):
    status = main(["edge", action, source, target])
    output = capsys.readouterr()
    assert "Traceback" not in output.out + output.err
    return status, output.err


@pytest.mark.parametrize("mapping", [UserDict, dict])
def test_parse_circuit_accepts_edge_mappings(mapping):
    circuit = _parse_circuit({
        "nodes": BASE["nodes"],
        "edges": [mapping(source="b", target="a")],
    })

    assert circuit.edges == [EdgeSpec(source="b", target="a")]


def test_edge_add_after_unfinished_entry(project, capsys):
    with project.open("ab") as config:
        config.write(b"edges:\n  -\n")
    before = project.read_bytes()

    status, error = run_edge(capsys, "add", "a", "b")

    assert status == 1
    assert "Invalid edge 1:" in error
    assert "source" in error and "target" in error
    assert project.read_bytes() == before


def test_edge_add_after_false_entry(project, capsys):
    with project.open("ab") as config:
        config.write(b"edges:\n  - false\n")
    before = project.read_bytes()

    status, error = run_edge(capsys, "add", "a", "b")

    assert status == 1
    assert "Invalid edge 1:" in error
    assert "source" in error and "target" in error
    assert project.read_bytes() == before


def test_edge_add_after_valid_entry(project, capsys):
    existing = {"source": "b", "target": "a"}
    project.write_text(yaml.safe_dump(dict(BASE, edges=[existing]), sort_keys=False))

    status, error = run_edge(capsys, "add", "a", "b")

    assert status == 0, error
    assert yaml.safe_load(project.read_bytes()) == dict(
        BASE, edges=[existing, {"source": "a", "target": "b"}]
    )


@pytest.mark.parametrize("seed", range(10))
def test_edge_edit_sequence(seed, project, capsys):
    rng = random.Random(seed)
    edges = []
    for step in range(50):
        action = rng.choices(["add", "rm", "interrupt"], weights=[4, 3, 2])[0]
        source, target = rng.choice([("a", "b"), ("b", "a")])
        edge = {"source": source, "target": target}
        context = (seed, step, action, edge)
        saved = project.read_bytes()
        expected_error = None
        if action == "interrupt":
            # Baton writes block sequences with the dash aligned with the key.
            suffix = b"-\n" if edges else b"edges:\n  -\n"
            project.write_bytes(saved + suffix)
            expected_error = f"Invalid edge {len(edges) + 1}:"
            action = "add"
        elif action == "add" and edge in edges:
            expected_error = f"Edge {source} -> {target} already exists"
        elif action == "rm" and edge not in edges:
            expected_error = f"Edge {source} -> {target} not found"

        before = project.read_bytes()
        status, error = run_edge(capsys, action, source, target)
        if expected_error:
            assert status == 1, context
            assert expected_error in error, (context, error)
            assert project.read_bytes() == before, context
            if before != saved:
                project.write_bytes(saved)  # Undo only the interrupted manual edit.
            continue

        assert status == 0, (context, error)
        if action == "add":
            edges.append(edge)
        else:
            edges.remove(edge)
        expected = dict(BASE)
        if edges:
            expected["edges"] = edges
        assert yaml.safe_load(project.read_bytes()) == expected, context
