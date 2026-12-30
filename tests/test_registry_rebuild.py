"""Rebuild circuits after edits to required and optional dependencies."""

from __future__ import annotations

import random
import time
from pathlib import Path

import pytest
import yaml

from baton.cli import main
from baton.config import CONFIG_FILENAME, load_circuit
from baton.manifest import MANIFEST_FILENAME
from baton.registry import derive_circuit, load_manifests
from baton.schemas import DependencySpec, EdgeSpec, ServiceManifest
from tests.test_registry import _write_manifest


@pytest.mark.parametrize("provider_first", [False, True])
def test_add_optional_provider_with_fixed_port(provider_first):
    consumer = ServiceManifest(
        name="n0", dependencies=[DependencySpec(name="n1", optional=True)],
    )
    initial = derive_circuit([consumer])
    assert initial.node_by_name("n0").port == 9001
    assert initial.edges == []

    provider = ServiceManifest(name="n1", port=9001)
    manifests = [provider, consumer] if provider_first else [consumer, provider]
    circuit = derive_circuit(manifests)
    assert circuit.node_by_name("n1").port == 9001
    assert circuit.node_by_name("n0").port == 9002
    assert circuit.edges == [EdgeSpec(source="n0", target="n1", label="depends-on")]


def test_remove_required_provider():
    consumer = ServiceManifest(name="n0", dependencies=[DependencySpec(name="n1")])
    circuit = derive_circuit([consumer, ServiceManifest(name="n1")])
    assert circuit.edges == [EdgeSpec(source="n0", target="n1", label="depends-on")]
    with pytest.raises(ValueError, match="not registered"):
        derive_circuit([consumer])


def test_duplicate_fixed_port():
    manifests = [ServiceManifest(name=name, port=9001) for name in ("n0", "n1")]
    with pytest.raises(ValueError, match="Port conflict"):
        derive_circuit(manifests)


@pytest.mark.parametrize("fixed_port", [8080, 9001])
def test_derive_save_at_port_limit(tmp_path: Path, capsys, fixed_port):
    config = tmp_path / CONFIG_FILENAME
    config.write_text("name: test\n")
    before = config.read_bytes()
    for i in range(1000):
        d = tmp_path / f"d{i:03d}"
        d.mkdir()
        data = {"name": f"n{i}"}
        if i == 999:
            data["port"] = fixed_port
        _write_manifest(d, data)

    rc = main(["service", "derive", "--save", "--dir", str(tmp_path)])
    if fixed_port == 9001:
        assert rc == 1
        assert capsys.readouterr().err == "Error: No available ports in range\n"
        assert config.read_bytes() == before
    else:
        assert rc == 0
        circuit = load_circuit(tmp_path)
        assert len(circuit.nodes) == 1000
        assert circuit.node_by_name("n998").port == 9999
        assert circuit.node_by_name("n999").port == 8080


@pytest.mark.parametrize("registered", [True, False])
def test_repeated_derive_save(tmp_path: Path, registered):
    config = tmp_path / CONFIG_FILENAME
    config.write_text("name: test\nservices: [a, sub/b]\n" if registered else "name: test\n")
    consumer = tmp_path / "a"
    provider = tmp_path / ("sub/b" if registered else "b")
    consumer.mkdir()
    provider.mkdir(parents=True)
    _write_manifest(consumer, {"name": "n0", "dependencies": [{"name": "n1", "optional": True}]})
    _write_manifest(provider, {"name": "n1", "port": 9001})

    for _ in range(2):
        assert main(["service", "derive", "--save", "--dir", str(tmp_path)]) == 0
        circuit = load_circuit(tmp_path)
        assert [(n.name, n.port) for n in circuit.nodes] == [("n0", 9002), ("n1", 9001)]
        assert circuit.edges == [EdgeSpec(source="n0", target="n1", label="depends-on")]

    saved = yaml.safe_load(config.read_text())
    if registered:
        assert saved["services"] == ["a", "sub/b"]
    else:
        assert "services" not in saved


def test_duplicate_manifest_name(tmp_path: Path):
    _write_manifest(tmp_path, {"name": "n0"})
    with pytest.raises(ValueError, match="Duplicate service names"):
        load_manifests([tmp_path, tmp_path])


def test_interrupted_manifest(tmp_path: Path):
    (tmp_path / MANIFEST_FILENAME).write_text("")
    with pytest.raises(ValueError, match="Empty"):
        load_manifests([tmp_path])


def test_repeated_rebuild_preserves_inputs():
    manifests = [
        ServiceManifest(
            name="n1", metadata={"key": "value"},
            dependencies=[DependencySpec(name="n0"), DependencySpec(name="n2", optional=True)],
        ),
        ServiceManifest(name="n0", port=8080),
    ]
    before = [m.model_dump() for m in manifests]
    first = derive_circuit(manifests)
    assert [m.model_dump() for m in manifests] == before
    assert derive_circuit(manifests) == first
    assert [m.model_dump() for m in manifests] == before


# Keep the same edit probabilities, using repeated registry reads for all
# repeat, concurrent and save trials.
_WEIGHTS = {
    "require": 14, "optional": 12, "drop": 10, "redirect": 8,
    "remove": 8, "restore": 8, "preview": 6, "reverse": 6,
    "duplicate": 4, "conflict": 4, "interrupt": 4, "repeat": 16,
}


def _rebuild(base: Path, present: set[int], required: set, optional: set, kind: str):
    active = present.copy()
    fixed = {2: 8080}
    if kind == "preview":
        active.add(1)
        fixed[1] = 9001
    elif kind == "conflict":
        active.add(1)
        fixed[0] = fixed[1] = 8100

    dirs = []
    for i in sorted(active, reverse=kind == "reverse"):
        dependencies: list[str | dict] = [f"n{t}" for s, t in sorted(required) if s == i]
        dependencies.extend(
            {"name": f"n{t}", "optional": True}
            for s, t in sorted(optional) if s == i
        )
        data = {"name": f"n{i}", "dependencies": dependencies}
        if i in fixed:
            data["port"] = fixed[i]
        d = base / str(i)
        _write_manifest(d, data)
        dirs.append(d)

    if kind == "duplicate":
        _write_manifest(base / "4", {"name": "n0"})
        with pytest.raises(ValueError, match="Duplicate service names"):
            load_manifests(dirs + [base / "4"])
        return
    if kind == "interrupt":
        (dirs[0] / MANIFEST_FILENAME).write_text("")
        with pytest.raises(ValueError, match="Empty"):
            load_manifests(dirs)
        return

    files = [d / MANIFEST_FILENAME for d in dirs]
    contents = [p.read_bytes() for p in files]
    manifests = load_manifests(dirs)
    before = [m.model_dump() for m in manifests]
    for _ in range(2 if kind == "repeat" else 1):
        if kind == "conflict":
            with pytest.raises(ValueError, match="Port conflict"):
                derive_circuit(manifests)
        elif any(s in active and t not in active for s, t in required):
            with pytest.raises(ValueError, match="not registered"):
                derive_circuit(manifests)
        else:
            circuit = derive_circuit(manifests)
            free = (p for p in range(9001, 10000) if p not in fixed.values())
            expected = {
                f"n{i}": fixed[i] if i in fixed else next(free)
                for i in sorted(active, reverse=kind == "reverse")
            }
            assert len(circuit.nodes) == len(active)
            assert {n.name: n.port for n in circuit.nodes} == expected
            assert sorted((e.source, e.target, e.label) for e in circuit.edges) == sorted(
                (f"n{s}", f"n{t}", "depends-on")
                for s, t in required | optional if s in active and t in active
            )
        assert [m.model_dump() for m in manifests] == before
        assert [p.read_bytes() for p in files] == contents


def test_seeded_registry_rebuilds(tmp_path: Path):
    start = time.monotonic()
    for i in range(5):
        (tmp_path / str(i)).mkdir()
    failures = []
    for seed in range(10):
        rng = random.Random(seed)
        present = {0}
        required: set[tuple[int, int]] = set()
        optional = {(0, 1)}
        for step in range(1, 51):
            kind = rng.choices(list(_WEIGHTS), weights=list(_WEIGHTS.values()))[0]
            if kind == "remove":
                present.discard(rng.randrange(1, 4))
            elif kind == "restore":
                present.add(rng.randrange(1, 4))
            elif kind in {"require", "optional", "drop", "redirect"}:
                source, target = rng.sample(range(4), 2)
                present.add(source)
                if kind == "redirect":
                    required = {e for e in required if e[0] != source}
                    optional = {e for e in optional if e[0] != source}
                required.discard((source, target))
                optional.discard((source, target))
                if kind == "optional":
                    optional.add((source, target))
                elif kind != "drop":
                    required.add((source, target))

            try:
                _rebuild(tmp_path, present, required, optional, kind)
            except (ValueError, AssertionError) as exc:
                failures.append(f"seed {seed}, step {step}, {kind}: {exc}")

    assert not failures, "\n".join(failures)
    assert time.monotonic() - start < 30
