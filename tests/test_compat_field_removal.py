"""Static compatibility checks across response field changes."""

from __future__ import annotations

import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest

from baton.compat import check_compatibility
from baton.schemas import DependencySpec, ServiceManifest
from tests.test_compat_contract_edges import _contract, _operation

ROUTES = {"/flat": "GET", "/rows": "POST", "/box": "GET", "/linked": "GET"}
FIELDS = ("code", "tag", "spare")
CLIENTS = ("c0", "c1", "c2")
ODDS = {
    "remove": 28,
    "restore": 14,
    "require": 10,
    "unrelated": 6,
    "omit": 6,
    "attach": 9,
    "typo": 4,
    "reverse": 5,
    "retry": 6,
    "interrupt": 6,
    "pair": 6,
}
Action = tuple[str, ...]


def _actions(seed: int) -> list[Action]:
    rng = random.Random(seed)
    result = []
    for _ in range(50):
        kind = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
        if kind in ("remove", "restore", "typo"):
            field = "cod" if kind == "typo" else rng.choice(FIELDS)
            result.append((kind, rng.choice(list(ROUTES)), field))
        elif kind == "require":
            result.append((kind, rng.choice(CLIENTS), rng.choice(("code", "tag"))))
        elif kind in ("unrelated", "omit", "attach"):
            result.append((kind, rng.choice(CLIENTS)))
        else:
            result.append((kind,))
    return result


def _write_spec(path: Path, fields: dict[str, set[str]], client: bool) -> None:
    paths = {}
    schemas = {}
    for route, method in ROUTES.items():
        keys = sorted(fields[route])
        schema: dict = {
            "type": "object",
            "properties": {k: {"type": "string"} for k in keys},
        }
        if keys:
            schema["required"] = keys
        if not client:
            schema["additionalProperties"] = False
        if route == "/flat":
            schemas["Flat"] = schema
            schema = {"$ref": "#/components/schemas/Flat"}
        elif route == "/box":
            schema = {
                "type": "object",
                "required": ["data"],
                "properties": {"data": schema},
            }
        else:
            if route == "/linked" and client:
                schemas["Item"] = schema
                schema = {"$ref": "#/components/schemas/Item"}
            schema = {"type": "array", "items": schema, "minItems": 1}
        status = "201" if method == "POST" else "200"
        paths[route] = {method.lower(): _operation(status, schema)}
    _contract(path, paths, schemas)


class _Case:
    def __init__(self, root: Path):
        self.root = root
        self.fields = {path: set(FIELDS) for path in ROUTES}
        self.needs = {"c0": {"code"}, "c1": {"tag"}, "c2": {"code", "tag"}}
        self.mode = {name: "attach" for name in CLIENTS}
        self.order = list(CLIENTS)
        self.provider = ServiceManifest(name="p0", api_spec="p0.json")
        self.save("p0")
        for name in CLIENTS:
            self.save(name)

    def save(self, name: str) -> None:
        fields = self.fields if name == "p0" else {p: self.needs[name] for p in ROUTES}
        _write_spec(self.root / f"{name}.json", fields, client=name != "p0")

    def snapshot(self) -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in self.root.iterdir()}

    def check(self, *action: str) -> None:
        kind, *args = action
        if kind in ("remove", "restore", "typo"):
            route, key = args
            if kind == "restore":
                self.fields[route].add(key)
            else:
                self.fields[route].discard(key)
            self.save("p0")
        elif kind == "require":
            name, key = args
            self.needs[name] = {key}
            self.save(name)
        elif kind in ("attach", "omit", "unrelated"):
            self.mode[args[0]] = kind
        elif kind == "reverse":
            self.order.reverse()

        clients = []
        expected = {}
        for name in self.order:
            mode = self.mode[name]
            dep = DependencySpec(
                name="p1" if mode == "unrelated" else "p0",
                expected_api="" if mode == "omit" else f"{name}.json",
            )
            clients.append(ServiceManifest(name=name, dependencies=[dep]))
            if mode == "attach":
                for path, offered in self.fields.items():
                    missing = self.needs[name] - offered
                    if missing:
                        expected[name, path] = missing

        original = deepcopy((self.provider, clients))
        files = self.snapshot()

        def read():
            return check_compatibility(self.provider, clients, base_dir=self.root)

        if kind == "interrupt":
            target = self.root / self.provider.api_spec
            target.write_bytes(b'{"paths":')
            try:
                with pytest.raises(json.JSONDecodeError):
                    read()
                assert self.snapshot() == {**files, target: b'{"paths":'}
            finally:
                target.write_bytes(files[target])

        if kind == "pair":
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(read) for _ in range(2)]
                reports = [job.result() for job in jobs]
        elif kind == "retry":
            first = deepcopy(read())
            assert self.snapshot() == files
            assert (self.provider, clients) == original
            reports = [first, read()]
        else:
            reports = [read()]

        assert self.snapshot() == files
        assert (self.provider, clients) == original
        assert reports[0] == reports[-1]
        for report in reports:
            actual = {}
            for issue in report.issues:
                pair = issue.consumer, issue.path
                assert pair not in actual
                assert issue.provider == "p0"
                assert issue.severity == "error"
                assert issue.path in ROUTES
                assert issue.method == ROUTES[issue.path]
                actual[pair] = set(re.findall(r"\w+", issue.detail)).intersection(FIELDS)
            assert actual == expected
            assert report.compatible is (not expected)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("field", ["code", "tag"])
def test_remove_required_field(tmp_path: Path, route: str, field: str):
    case = _Case(tmp_path)
    case.check("baseline")
    case.check("remove", route, field)


@pytest.mark.parametrize("route", ROUTES)
def test_restore_required_fields(tmp_path: Path, route: str):
    case = _Case(tmp_path)
    for action in ("remove", "restore"):
        for field in ("code", "tag"):
            case.check(action, route, field)


@pytest.mark.parametrize("action", ["retry", "pair", "interrupt"])
def test_read_after_removal(tmp_path: Path, action: str):
    case = _Case(tmp_path)
    case.check("remove", "/rows", "code")
    case.check(action)


def test_field_changes(tmp_path: Path):
    start = time.monotonic()
    failures = []
    for seed in range(10):
        root = tmp_path / str(seed)
        root.mkdir()
        case = _Case(root)
        case.check("baseline")
        for step, action in enumerate(_actions(seed), 1):
            try:
                case.check(*action)
            except AssertionError as error:
                failures.append((seed, step, action, str(error)))
    assert time.monotonic() - start < 30
    assert not failures, failures[0]
