"""Static compatibility checks across response field changes."""

from __future__ import annotations

import json
import random
import time
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest

from baton.compat import check_compatibility
from baton.schemas import DependencySpec, ServiceManifest
from tests.test_compat_contract_edges import _compare, _contract, _operation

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
                        prefix = {"/flat": "", "/box": "data."}.get(path, "[].")
                        expected[name, path] = {prefix + key for key in missing}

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
                actual[pair] = _missing_fields(issue.detail)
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


def _missing_fields(detail: str) -> set[str]:
    prefix = "Missing required properties: "
    assert detail.startswith(prefix)
    fields = literal_eval(detail[len(prefix):])
    assert isinstance(fields, set)
    return fields


def _check_response(tmp_path, actual, expected, schemas=None, version="3.1.0"):
    def write(name, schema):
        path = tmp_path / name
        paths = {"/items": {"get": _operation("200", schema)}}
        _contract(path, paths, schemas)
        spec = json.loads(path.read_text())
        spec["openapi"] = version
        path.write_text(json.dumps(spec))
        return name

    return _compare(tmp_path, write("actual.json", actual), write("expected.json", expected))


def _rows(items):
    return {"type": "array", "items": items}


@pytest.mark.parametrize("items", [True, {}, False])
def test_unconstrained_items(tmp_path: Path, items):
    assert _check_response(tmp_path, _rows(items), _rows(items)).compatible
    required = {"type": "object", "required": ["id"]}
    report = _check_response(tmp_path, _rows(items), _rows(required))
    if items is False:
        assert report.compatible
    else:
        assert not report.compatible
        issue, = report.issues
        assert _missing_fields(issue.detail) == {"[].id"}


def test_composed_fields(tmp_path: Path):
    field = {"type": "object", "properties": {"id": {"type": "string"}}}
    required = {"type": "object", "required": ["id"]}
    actual = {"type": "object", "allOf": [field]}
    assert _check_response(tmp_path, actual, required).compatible
    expected = {"type": "object", "allOf": [field, required]}
    report = _check_response(tmp_path, {"type": "object"}, expected)
    assert not report.compatible
    issue, = report.issues
    assert _missing_fields(issue.detail) == {"id"}


def test_nested_numeric_subtype(tmp_path: Path):
    integer = _rows({"type": "integer"})
    number = _rows({"type": "number"})
    assert _check_response(tmp_path, integer, number).compatible
    assert not _check_response(tmp_path, number, integer).compatible


@pytest.mark.parametrize("version", ["3.0.3", "3.1.0"])
def test_path_reference_and_siblings(tmp_path: Path, version: str):
    ref = "#/paths/~1items/get/responses/200/content/application~1json/schema/properties/base"
    base = {"type": "object", "required": ["id"]}
    linked = {"$ref": ref, "required": ["extra"]}
    expected = {"type": "object", "properties": {"base": base, "rows": _rows(linked)}}
    actual = {"type": "object", "properties": {"rows": _rows({"type": "object"})}}
    report = _check_response(tmp_path, actual, expected, version=version)
    assert not report.compatible
    issue, = report.issues
    missing = {"rows[].id"}
    if version == "3.1.0":
        missing.add("rows[].extra")
    assert _missing_fields(issue.detail) == missing


def test_shared_untyped_item_fields(tmp_path: Path):
    keys = ("buyer", "order")
    ref = {"$ref": "#/components/schemas/Item"}
    schemas = {"Item": {"required": ["id"], "properties": {"id": {"type": "string"}}}}
    expected = {"type": "object", "properties": {key: _rows(ref) for key in keys}}
    empty = {"$ref": "#/components/schemas/Empty"}
    schemas["Empty"] = {"type": "object", "properties": {}}
    actual = {"type": "object", "properties": {key: _rows(empty) for key in keys}}
    report = _check_response(tmp_path, actual, expected, schemas)
    assert not report.compatible
    issue, = report.issues
    assert _missing_fields(issue.detail) == {"buyer[].id", "order[].id"}


def test_composed_requirements(tmp_path: Path):
    expected = {"allOf": [{"required": ["id"]}]}
    report = _check_response(tmp_path, {"type": "object"}, expected)
    assert not report.compatible
    issue, = report.issues
    assert _missing_fields(issue.detail) == {"id"}


def test_reference_siblings_ignored_in_30(tmp_path: Path):
    schemas = {"Item": {"type": "object"}}
    linked = {"$ref": "#/components/schemas/Item", "required": ["extra"]}
    report = _check_response(tmp_path, {"type": "object"}, linked, schemas, "3.0.3")
    assert report.compatible


def test_shared_object_paths(tmp_path: Path):
    keys = ("buyer", "order")
    schemas = {"Item": {"type": "object", "required": ["id"]}, "Empty": {"type": "object"}}

    def response(name):
        ref = {"$ref": f"#/components/schemas/{name}"}
        return {"type": "object", "properties": dict.fromkeys(keys, ref)}

    report = _check_response(tmp_path, response("Empty"), response("Item"), schemas)
    assert not report.compatible
    issue, = report.issues
    assert _missing_fields(issue.detail) == {"buyer.id", "order.id"}


def test_recursive_items_without_provider_constraints(tmp_path: Path):
    ref = {"$ref": "#/components/schemas/Rows"}
    schemas = {"Rows": _rows(ref)}
    report = _check_response(tmp_path, {"type": "array"}, ref, schemas)
    assert report.compatible
    assert report.issues == []


def test_remove_last_closed_property(tmp_path: Path):
    def write(name, schema):
        paths = {"/x": {"get": _operation("200", schema)}}
        (tmp_path / name).write_text(json.dumps({"openapi": "3.0.3", "paths": paths}))
        return name

    expected = write("expected.json", {"type": "object", "required": ["id"]})

    def check(properties):
        schema = {"properties": properties, "additionalProperties": False}
        return _compare(tmp_path, write("actual.json", schema), expected)

    fields = {"id": {"type": "string"}}
    assert check(fields).compatible
    report = check({})
    assert check(fields).compatible
    assert not report.compatible
    issue, = report.issues
    assert (issue.consumer, issue.path, issue.method) == ("viewer", "/x", "GET")
    assert _missing_fields(issue.detail) == {"id"}


def test_nullable_object_items(tmp_path: Path):
    expected = _rows({"type": ["object", "null"], "required": ["id"]})
    report = _check_response(tmp_path, _rows({"type": "object"}), expected)
    assert not report.compatible
    issue, = report.issues
    assert _missing_fields(issue.detail) == {"[].id"}
    assert _check_response(tmp_path, _rows({"type": "null"}), expected).compatible


def test_yaml_field_name(tmp_path: Path):
    path = tmp_path / "fields.yaml"
    path.write_text("""openapi: 3.0.3
paths:
  /x:
    get:
      responses:
        '200':
          description: Success
          content:
            application/json:
              schema:
                properties: {on: {type: boolean}}
                required: [on]
""")
    quoted = tmp_path / "quoted.yaml"
    quoted.write_text(path.read_text().replace("{on:", "{'on':").replace("[on]", "['on']"))
    assert _compare(tmp_path, quoted.name, quoted.name).compatible
    assert _compare(tmp_path, path.name, path.name).compatible
    assert _compare(tmp_path, path.name, quoted.name).compatible


def test_literal_and_nested_field_names(tmp_path: Path):
    nested = {"type": "object", "required": ["id"]}
    expected = {"required": ["data.id"], "properties": {"data": nested}}
    fields = {"data": {"type": "object"}, "data.id": {"type": "string"}}
    report = _check_response(tmp_path, {"properties": fields}, expected)
    issue, = report.issues
    assert _missing_fields(issue.detail) == {"data.id"}
    del fields["data.id"]
    report = _check_response(tmp_path, {"properties": fields}, expected)
    assert not report.compatible
    issue, = report.issues
    assert _missing_fields(issue.detail) == {'["data.id"]', "data.id"}


def _write_array_response(tmp_path, name, item, schemas=None):
    schema = {**_rows(item), "minItems": 1}
    paths = {"/x": {"get": _operation("200", schema)}}
    spec = {"openapi": "3.1.0", "paths": paths}
    if schemas:
        spec["components"] = {"schemas": schemas}
    (tmp_path / name).write_text(json.dumps(spec))
    return name


@pytest.mark.parametrize("referenced", [False, True])
@pytest.mark.parametrize("removed", [False, True])
def test_closed_array_item_with_allof(tmp_path: Path, referenced: bool, removed: bool):
    fields = {"id": {"type": "string"}}
    required = {"type": "object", "required": ["id"], "properties": fields}
    if referenced:
        ref = {"$ref": "#/components/schemas/Item"}
        expected = _write_array_response(tmp_path, "expected.json", ref, {"Item": required})
    else:
        expected = _write_array_response(tmp_path, "expected.json", required)
    actual = _write_array_response(tmp_path, "actual.json", {
        "type": "object",
        "properties": {} if removed else fields,
        "additionalProperties": False,
        "allOf": [{"properties": fields}],
    })
    report = _compare(tmp_path, actual, expected)
    if removed:
        assert not report.compatible
        issue, = report.issues
        assert (issue.consumer, issue.path, issue.method) == ("viewer", "/x", "GET")
        assert _missing_fields(issue.detail) == {"[].id"}
    else:
        assert report.compatible
        assert report.issues == []


@pytest.mark.parametrize("removed", [True, False])
def test_required_field_in_oneof_items(tmp_path: Path, removed: bool):
    required = {"type": "object", "required": ["id"], "properties": {"id": {}}}
    ref = {"$ref": "#/components/schemas/Item"}
    expected = _write_array_response(tmp_path, "expected.json", ref, {"Item": required})

    def alternative(field, kind):
        return {
            "type": "object",
            "required": [field],
            "properties": {field: {"type": kind}},
            "additionalProperties": False,
        }

    item = {"oneOf": [
        alternative("id", "string"),
        alternative("other" if removed else "id", "integer"),
    ]}
    actual = _write_array_response(tmp_path, "actual.json", item)
    report = _compare(tmp_path, actual, expected)
    if removed:
        assert not report.compatible
        issue, = report.issues
        assert _missing_fields(issue.detail) == {"[].id"}
    else:
        assert report.compatible
        assert report.issues == []
