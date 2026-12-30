"""Seeded circuit edits and inspection of persisted topology."""

from __future__ import annotations

import errno
import json
import os
import random
from itertools import permutations
from pathlib import Path

import pytest
from pydantic import ValidationError

from baton.circuit import (
    add_edge,
    add_node,
    has_cycle,
    longest_path,
    remove_edge,
    remove_node,
    topological_sort,
)
from baton.schemas import CircuitSpec, EdgeSpec, NodeSpec
from baton.state import BATON_DIR, CIRCUIT_FILE, load_circuit_spec, save_circuit_spec

PORTS = {"start": 9001, "step-a": 9002, "step_a": 9003, "end": 9004}
EDGES = {("start", "step-a"): "first", ("step-a", "step_a"): "", ("step_a", "end"): ""}


@pytest.fixture
def chain() -> CircuitSpec:
    return CircuitSpec(
        name="chain",
        nodes=[NodeSpec(name=name, port=port) for name, port in PORTS.items()],
        edges=[
            EdgeSpec(source=a, target=b, label=label)
            for (a, b), label in EDGES.items()
        ],
    )


class TestCircuitPersistence:
    @pytest.mark.parametrize("through_link", [False, True])
    def test_save_circuit_file(self, chain, tmp_path: Path, through_link):
        real = tmp_path / "real"
        save_circuit_spec(chain, real)
        project = real
        if through_link:
            project = tmp_path / "alias"
            link = project / BATON_DIR / CIRCUIT_FILE
            link.parent.mkdir(parents=True)
            link.symlink_to("../../real/.baton/circuit.json")

        updated = add_edge(chain, "end", "start")
        assert save_circuit_spec(updated, project) is None
        assert (project / BATON_DIR / CIRCUIT_FILE).is_symlink() == through_link
        assert load_circuit_spec(project) == updated
        assert load_circuit_spec(real) == updated

    def test_long_relative_project_path(self, chain, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        project = Path(*(["a" * 228] * 4))
        assert save_circuit_spec(chain, project) is None
        assert load_circuit_spec(project) == chain

    @pytest.mark.parametrize("width", [248, 250])
    def test_replace_at_path_limit(self, chain, tmp_path: Path, monkeypatch, width):
        monkeypatch.chdir(tmp_path)
        project = Path(*(["a" * width] * 4))
        path = project / BATON_DIR / CIRCUIT_FILE
        path.parent.mkdir(parents=True)
        path.write_text(chain.model_dump_json())
        assert load_circuit_spec(project) == chain

        # Exercise the 1024-byte limit even on systems with a larger PATH_MAX.
        original_open = os.open

        def limited_open(filename, *args, **kwargs):
            if len(os.fsencode(filename)) >= 1024:
                raise OSError(errno.ENAMETOOLONG, "File name too long", filename)
            return original_open(filename, *args, **kwargs)

        updated = add_edge(chain, "end", "start")
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", limited_open)
            assert save_circuit_spec(updated, project) is None
        assert load_circuit_spec(project) == updated

    @pytest.mark.parametrize("save_dir", [Path("project"), Path("alias/..")])
    def test_save_through_project_path(self, chain, tmp_path: Path, monkeypatch, save_dir):
        monkeypatch.chdir(tmp_path)
        project = Path("project")
        child = project / "child"
        child.mkdir(parents=True)
        Path("alias").symlink_to(child, target_is_directory=True)
        save_circuit_spec(chain, project)

        updated = add_edge(chain, "end", "start")
        save_circuit_spec(updated, save_dir)
        assert load_circuit_spec(project) == updated
        assert load_circuit_spec(save_dir) == updated

    def test_interrupted_save(self, chain, project_dir: Path, monkeypatch):
        save_circuit_spec(chain, project_dir)
        path = project_dir / BATON_DIR / CIRCUIT_FILE
        snapshot = path.read_bytes()
        updated = add_edge(chain, "end", "start")

        def interrupt_dump(obj, fp, **kwargs):
            fp.write("{")
            fp.flush()
            raise OSError("interrupted save")

        with monkeypatch.context() as patch:
            patch.setattr("baton.state.json.dump", interrupt_dump)
            with pytest.raises(OSError, match="interrupted save"):
                save_circuit_spec(updated, project_dir)

        assert load_circuit_spec(project_dir) == chain
        assert path.read_bytes() == snapshot

    def test_duplicate_edge_edit(self, chain, project_dir: Path):
        save_circuit_spec(chain, project_dir)
        with pytest.raises(ValueError, match="already exists"):
            add_edge(chain, "start", "step-a", label="second")
        loaded = load_circuit_spec(project_dir)
        assert loaded == chain
        assert loaded.neighbors("start") == ["step-a"]
        assert loaded.dependents("step-a") == ["start"]

    def test_duplicate_edge_construction(self, chain):
        duplicate = EdgeSpec(source="start", target="step-a", label="second")
        with pytest.raises(ValidationError):
            CircuitSpec(name=chain.name, nodes=chain.nodes, edges=[*chain.edges, duplicate])
        assert chain.neighbors("start") == ["step-a"]

    def test_duplicate_edge_reload(self, chain, project_dir: Path):
        save_circuit_spec(chain, project_dir)
        path = project_dir / BATON_DIR / CIRCUIT_FILE
        data = json.loads(path.read_text())
        data["edges"].append({"source": "start", "target": "step-a", "label": "second"})
        path.write_text(json.dumps(data))
        with pytest.raises(ValidationError):
            load_circuit_spec(project_dir)


def _max_hops(ports, edges):
    # A walk of n hops among n nodes must revisit a node.
    reachable = set(ports)
    for hops in range(len(ports)):
        reachable = {b for a, b in edges if a in reachable}
        if not reachable:
            return hops
    return -1 if ports else 0


def _check_topology(circuit, ports, edges):
    assert circuit.name == "chain"
    assert sorted((n.name, n.port) for n in circuit.nodes) == sorted(ports.items())
    assert sorted((e.source, e.target, e.label) for e in circuit.edges) == sorted(
        (a, b, label) for (a, b), label in edges.items()
    )
    for name, port in ports.items():
        node = circuit.node_by_name(name)
        assert node is not None
        assert node.port == port
        assert sorted(circuit.neighbors(name)) == sorted(b for a, b in edges if a == name)
        assert sorted(circuit.dependents(name)) == sorted(a for a, b in edges if b == name)

    hops = _max_hops(ports, edges)
    assert has_cycle(circuit) == (hops == -1)
    assert longest_path(circuit) == hops
    if hops == -1:
        with pytest.raises(ValueError, match="cycle"):
            topological_sort(circuit)
    else:
        order = topological_sort(circuit)
        assert sorted(order) == sorted(ports)
        assert all(order.index(a) < order.index(b) for a, b in edges)


@pytest.mark.parametrize("seed", range(10))
def test_circuit_inspection_sequence(seed, chain, project_dir: Path):
    rng = random.Random(seed)
    ports = PORTS.copy()
    edges = EDGES.copy()
    names = [*ports, "branch", "join", "extra"]
    circuit = chain

    for step in range(50):
        unused = [name for name in names if name not in ports]
        missing = [pair for pair in permutations(ports, 2) if pair not in edges]
        weights = {
            "add_node": 3 if unused else 0,
            "remove_node": 2 if len(ports) > 2 else 0,
            "add_edge": 6 if missing else 0,
            "remove_edge": 3 if edges else 0,
            "reorder": 4,
        }
        action = rng.choices(list(weights), weights=list(weights.values()))[0]
        if action == "add_node":
            name = rng.choice(unused)
            circuit = add_node(circuit, name)
            ports[name] = next(p for p in range(9001, 9008) if p not in ports.values())
        elif action == "remove_node":
            name = rng.choice(list(ports))
            circuit = remove_node(circuit, name)
            del ports[name]
            edges = {pair: label for pair, label in edges.items() if name not in pair}
        elif action == "add_edge":
            a, b = rng.choice(missing)
            label = f"link-{step}"
            circuit = add_edge(circuit, a, b, label=label)
            edges[a, b] = label
        elif action == "remove_edge":
            a, b = rng.choice(list(edges))
            circuit = remove_edge(circuit, a, b)
            del edges[a, b]
        else:
            data = circuit.model_dump()
            data["nodes"].reverse()
            rng.shuffle(data["edges"])
            circuit = CircuitSpec(**data)

        _check_topology(circuit, ports, edges)
        assert CircuitSpec.model_validate(circuit.model_dump()) == circuit
        save_circuit_spec(circuit, project_dir)
        loaded = load_circuit_spec(project_dir)
        assert loaded is not None
        _check_topology(loaded, ports, edges)
        circuit = loaded
