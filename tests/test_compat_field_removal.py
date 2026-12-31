"""Response field removal through the public compatibility checker."""

import ast
import asyncio
import json
import random
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest

from baton.compat import CompatReport, check_compatibility, validate_service_runtime
from baton.schemas import DependencySpec, ServiceManifest
from tests.test_compat_contract_edges import _operation


_ITEM = {"$ref": "#/components/schemas/Item"}
_STRING = {"type": "string"}


def _client(name: str, dependency: str = "p", attached: bool = True) -> ServiceManifest:
    expected = f"{name}.json" if attached else ""
    return ServiceManifest(
        name=name,
        dependencies=[DependencySpec(name=dependency, expected_api=expected)],
    )


def _object(*fields: str) -> dict:
    return {"type": "object", "properties": {name: _STRING for name in fields}}


def _requires(*fields: str) -> dict:
    return {**_object(*fields), "required": list(fields)}


def _closed(name: str, kind: str) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": kind}},
        "required": [name],
        "additionalProperties": False,
    }


def _array(item: dict) -> dict:
    return {"type": "array", "minItems": 1, "items": item}


def _write(
    tmp_path: Path,
    name: str,
    schemas: dict,
    item: dict | None = None,
    version: str = "3.1.0",
):
    paths = {}
    for route, schema in schemas.items():
        if route == "/rows":
            paths[route] = {"post": _operation("201", schema)}
        else:
            paths[route] = {"get": _operation("200", schema)}
    spec = {"openapi": version, "paths": paths}
    if item is not None:
        spec["components"] = {"schemas": {"Item": item}}
    (tmp_path / f"{name}.json").write_text(json.dumps(spec))


def _check(tmp_path: Path, *names: str) -> CompatReport:
    provider = ServiceManifest(name="p", api_spec="p.json")
    return check_compatibility(provider, [_client(name) for name in names], tmp_path)


def _paths(detail: str) -> list[str]:
    # Accept the checker's set representation or a comma-separated list.
    assert "missing" in detail.lower(), detail
    value = detail.split(":", 1)[-1].strip()
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1]
    elif value.startswith("['") and value.endswith("]"):
        value = value[1:-1]
    paths = []
    for part in value.split(","):
        field = part.strip()
        if field.startswith(("'", '"')):
            field = ast.literal_eval(field)
        paths.append(field)
    return sorted(paths)


def _assert_report(report: CompatReport, expected: dict):
    actual = [
        (i.consumer, i.provider, i.method, i.path, i.severity, _paths(i.detail))
        for i in report.issues
    ]
    wanted = [
        (client, "p", method, route, "error", sorted(fields))
        for (client, method, route), fields in expected.items()
    ]
    assert sorted(actual) == sorted(wanted)
    assert report.compatible is (not expected)


@pytest.mark.parametrize(
    "version, restriction",
    [("3.1.0", "unevaluatedProperties"), ("3.0.3", "additionalProperties")],
)
def test_last_declared_field(tmp_path: Path, version: str, restriction: str):
    _write(tmp_path, "c", {"/x": _requires("id")}, version=version)
    _write(tmp_path, "d", {"/x": {"allOf": [_requires("id")]}}, version=version)
    errors = {(name, "GET", "/x"): ["id"] for name in ("c", "d")}
    for props, expected in [({"id": _STRING}, {}), ({}, errors), ({"id": _STRING}, {})]:
        schema = {"properties": props, restriction: False}
        _write(tmp_path, "p", {"/x": schema}, version=version)
        _assert_report(_check(tmp_path, "c", "d"), expected)


@pytest.mark.parametrize("keep_label", [False, True])
def test_shared_requirement_in_referenced_alternatives(tmp_path: Path, keep_label: bool):
    item = {"oneOf": [_closed("id", "string"), _closed("id", "integer")]}
    if keep_label:
        for branch in item["oneOf"]:
            branch["properties"]["label"] = _STRING
    _write(tmp_path, "c", {"/x": _array(_ITEM)}, item)
    _write(tmp_path, "d", {"/x": _array(_requires("label"))})
    clients = ("c", "d") if keep_label else ("c",)
    initial = _closed("id", "string")
    if keep_label:
        initial["properties"]["label"] = _STRING
    removed = _closed("label", "string")
    errors = {("c", "GET", "/x"): ["[].id"]}
    for actual, expected in [(initial, {}), (removed, errors), (initial, {})]:
        _write(tmp_path, "p", {"/x": _array(actual)})
        _assert_report(_check(tmp_path, *clients), expected)


def test_every_provider_alternative_must_offer_id(tmp_path: Path):
    _write(tmp_path, "c", {"/x": _array(_ITEM)}, {"type": "object", "required": ["id"]})
    errors = {("c", "GET", "/x"): ["[].id"]}
    for field, expected in [("id", {}), ("other", errors), ("id", {})]:
        item = {"oneOf": [_closed("id", "string"), _closed(field, "integer")]}
        _write(tmp_path, "p", {"/x": _array(item)})
        _assert_report(_check(tmp_path, "c"), expected)


@pytest.mark.parametrize("field", ["other", "label"])
def test_matching_alternatives_in_separate_documents(tmp_path: Path, field: str):
    for name in ("c", "p"):
        item = {"oneOf": [_closed("id", "string"), _ITEM]}
        key = "other" if name == "c" else field
        _write(tmp_path, name, {"/x": _array(item)}, _closed(key, "integer"))
    report = _check(tmp_path, "c")
    if field == "other":
        _assert_report(report, {})
    else:
        assert report.compatible is False
        issue, = report.issues
        assert (issue.consumer, issue.provider, issue.method, issue.path, issue.severity) == (
            "c", "p", "GET", "/x", "error",
        )
        assert _paths(issue.detail) == ["[].id", "[].other"]


def test_all_of_combines_typeless_requirements_and_declarations(tmp_path: Path):
    client = {"allOf": [{"required": ["id"]}, {"required": ["label"]}]}
    _write(tmp_path, "c", {"/x": client})
    for fields in [("id", "label"), ("id",), ("label",)]:
        provider = {"allOf": [_object(key) for key in fields], "unevaluatedProperties": False}
        _write(tmp_path, "p", {"/x": provider})
        missing = {"id", "label"} - set(fields)
        expected = {("c", "GET", "/x"): missing} if missing else {}
        _assert_report(_check(tmp_path, "c"), expected)


@pytest.mark.parametrize(
    "literal, nested, missing",
    [
        (False, False, ['["data.id"]', "data.id"]),
        (True, False, ["data.id"]),
        (False, True, ['["data.id"]']),
        (True, True, []),
    ],
)
def test_literal_and_nested_fields(tmp_path: Path, literal: bool, nested: bool, missing: list):
    client = _requires("data", "data.id")
    client["properties"]["data"] = _requires("id")
    provider = _object("data.id") if literal else _object()
    provider["properties"]["data"] = _object("id") if nested else _object()
    _write(tmp_path, "c", {"/box": client})
    _write(tmp_path, "p", {"/box": provider})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/box"): missing} if missing else {})


@pytest.mark.parametrize("recursive", [False, True])
def test_reused_reference_at_distinct_paths(tmp_path: Path, recursive: bool):
    box = {"type": "object", "properties": {"buyer": _ITEM, "order": _ITEM}}
    for name, item in [("c", _requires("id")), ("p", _object())]:
        if recursive:
            item["properties"]["next"] = _ITEM
        _write(tmp_path, name, {"/box": box}, item)
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/box"): ["buyer.id", "order.id"]})


@pytest.mark.parametrize("client_ref", [False, True])
@pytest.mark.parametrize("provider_ref", [False, True])
def test_closed_item_limits_all_of(tmp_path: Path, client_ref: bool, provider_ref: bool):
    client = _requires("id")
    _write(tmp_path, "c", {"/rows": _array(_ITEM if client_ref else client)}, client)
    errors = {("c", "POST", "/rows"): ["[].id"]}
    for props, expected in [({}, errors), ({"id": _STRING}, {})]:
        item = {"properties": props, "additionalProperties": False, "allOf": [_object("id")]}
        _write(tmp_path, "p", {"/rows": _array(_ITEM if provider_ref else item)}, item)
        _assert_report(_check(tmp_path, "c"), expected)


@pytest.mark.parametrize("kind", ["object", "null"])
def test_nullable_items(tmp_path: Path, kind: str):
    client = {"type": ["object", "null"], "required": ["id"]}
    _write(tmp_path, "c", {"/rows": _array(client)})
    actual = _object() if kind == "object" else {"type": "null"}
    _write(tmp_path, "p", {"/rows": _array(actual)})
    errors = {("c", "POST", "/rows"): ["[].id"]} if kind == "object" else {}
    _assert_report(_check(tmp_path, "c"), errors)


@pytest.mark.parametrize("quote_client", [False, True])
def test_yaml_field_spelling(tmp_path: Path, quote_client: bool):
    def write(name: str, quoted: bool, present: bool):
        fields = '"on", "17", "2026-04-05"' if quoted else "on, 17, 2026-04-05"
        props = ", ".join(f"{key}: {{type: string}}" for key in fields.split(", "))
        required = f"required: [{fields}]" if name == "c" else ""
        (tmp_path / f"{name}.yaml").write_text(f"""openapi: 3.1.0
paths:
  /flags:
    get:
      responses:
        "200":
          description: Success
          content:
            application/json:
              schema:
                type: object
                properties:
                  data:
                    type: object
                    {required}
                    properties: {{{props if present else ""}}}
""")

    write("c", quote_client, True)
    provider = ServiceManifest(name="p", api_spec="p.yaml")
    client = ServiceManifest(
        name="c", dependencies=[DependencySpec(name="p", expected_api="c.yaml")]
    )
    errors = {("c", "GET", "/flags"): ["data.on", "data.17", "data.2026-04-05"]}
    for present, expected in [(True, {}), (False, errors), (True, {})]:
        write("p", not quote_client, present)
        _assert_report(check_compatibility(provider, [client], tmp_path), expected)


def test_absent_response_schema_is_not_an_empty_object(tmp_path: Path):
    _write(tmp_path, "c", {"/x": _requires("id")})
    operation = {"responses": {"200": {"description": "Success"}}}
    spec = {"openapi": "3.1.0", "paths": {"/x": {"get": operation}}}
    (tmp_path / "p.json").write_text(json.dumps(spec))
    _assert_report(_check(tmp_path, "c"), {})
    _write(tmp_path, "p", {"/x": {"properties": {}}})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["id"]})


_OPERATIONS = {
    "/flat": ("GET", ""),
    "/box": ("GET", "data."),
    "/rows": ("POST", "[]."),
    "/linked": ("GET", "[]."),
}


def _write_fields(tmp_path: Path, name: str, fields: dict):
    build = _object if name == "p" else _requires
    shapes = {route: build(*sorted(names)) for route, names in fields.items()}
    schemas = {
        "/flat": shapes["/flat"],
        "/box": {"type": "object", "properties": {"data": shapes["/box"]}},
        "/rows": _array(shapes["/rows"]),
        "/linked": _array(_ITEM),
    }
    _write(tmp_path, name, schemas, shapes["/linked"])


@pytest.mark.parametrize("seed", range(10))
def test_contract_edits(tmp_path: Path, seed: int):
    rng = random.Random(seed)
    provider = ServiceManifest(name="p", api_spec="p.json")
    offered = {route: {"code", "tag", "spare"} for route in _OPERATIONS}
    initial = {"c": {"code"}, "d": {"tag"}, "e": {"code", "tag"}}
    required = {
        name: {route: fields.copy() for route in _OPERATIONS}
        for name, fields in initial.items()
    }
    order = list(initial)
    state = dict.fromkeys(order, "attached")
    _write_fields(tmp_path, "p", offered)
    for name in order:
        _write_fields(tmp_path, name, required[name])

    # Alternate between two missing paths in one operation and two affected operations.
    routes = list(_OPERATIONS)
    rng.shuffle(routes)
    history = []
    for round_no in range(5):
        route = routes[round_no % len(routes)]
        field = rng.choice(["code", "tag"])
        second = route if round_no % 2 else routes[(round_no + 1) % len(routes)]
        other = "tag" if field == "code" else "code"
        detached, unrelated, changed = rng.sample(order, 3)
        edits = ["change", "absent", "unrelated", "reverse", "noop"]
        rng.shuffle(edits)
        actions = ["remove", "remove_more", *edits, "reattach", "reconnect", "restore"]
        for action in actions:
            if action == "remove":
                offered[route].remove(field)
            elif action == "remove_more":
                offered[second].remove(other)
            elif action == "restore":
                offered[route].add(field)
                offered[second].add(other)
            elif action == "noop":
                offered[route].discard("unknown")
            elif action == "change":
                target = rng.choice(routes)
                choices = [
                    fields for fields in initial.values() if fields != required[changed][target]
                ]
                required[changed][target] = rng.choice(choices).copy()
                _write_fields(tmp_path, changed, required[changed])
            elif action == "absent":
                state[detached] = "absent"
            elif action == "unrelated":
                state[unrelated] = "unrelated"
            elif action == "reattach":
                state[detached] = "attached"
            elif action == "reconnect":
                state[unrelated] = "attached"
            else:
                order.reverse()
            if action in ("remove", "remove_more", "restore", "noop"):
                _write_fields(tmp_path, "p", offered)

            clients = [
                _client(name, "q" if state[name] == "unrelated" else "p", state[name] != "absent")
                for name in order
            ]
            expected = {}
            for name in order:
                if state[name] != "attached":
                    continue
                for path, (method, prefix) in _OPERATIONS.items():
                    missing = required[name][path] - offered[path]
                    if missing:
                        expected[name, method, path] = [prefix + key for key in missing]
            report = check_compatibility(provider, clients, tmp_path)
            history.append((deepcopy(report), expected))

    assert len(history) == 50
    for report, expected in history:
        _assert_report(report, expected)


def test_independent_reads_and_recovery(tmp_path: Path):
    provider = ServiceManifest(name="p", api_spec="p.json")
    clients = [_client("c"), _client("d")]
    manifests = deepcopy((provider, clients))
    schemas = {"/linked": _array(_ITEM)}
    _write(tmp_path, "p", schemas, _object("tag"))
    for client in clients:
        _write(tmp_path, client.name, schemas, _requires("code"))

    def contents():
        return {path: path.read_bytes() for path in tmp_path.iterdir()}

    def read():
        return check_compatibility(provider, clients, tmp_path)

    def simultaneous():
        barrier.wait()
        return read()

    original = contents()
    reports = [read(), read()]
    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(simultaneous) for _ in range(2)]
        reports.extend(future.result() for future in futures)
    after_parallel = contents()

    second = tmp_path / "d.json"
    second.write_bytes(b'{"paths":')
    incomplete = contents()
    with pytest.raises(json.JSONDecodeError):
        read()
    after_failure = contents()
    second.write_bytes(original[second])
    reports.append(read())
    after_retry = contents()
    previous = deepcopy(reports)

    _write(tmp_path, "p", schemas, _object("code", "tag"))
    restored = contents()
    fresh = [read(), read()]

    assert (provider, clients) == manifests
    assert after_parallel == after_retry == original
    assert after_failure == incomplete
    assert contents() == restored
    assert reports == previous
    errors = {(name, "GET", "/linked"): ["[].code"] for name in ("c", "d")}
    for report in reports:
        _assert_report(report, errors)
    for report in fresh:
        _assert_report(report, {})


def test_yaml_boolean_closes_object(tmp_path: Path):
    _write(tmp_path, "c", {"/x": _requires("id")})
    schema = {"additionalProperties": False, "allOf": [_object("id")]}
    _write(tmp_path, "p", {"/x": schema})
    raw = (tmp_path / "p.json").read_text()
    (tmp_path / "p.yaml").write_text(raw.replace("false", "FALSE"))
    provider = ServiceManifest(name="p", api_spec="p.yaml")
    report = check_compatibility(provider, [_client("c")], tmp_path)
    _assert_report(report, {("c", "GET", "/x"): ["id"]})


@pytest.mark.parametrize("keyword", ["const", "enum"])
def test_tag_selects_required_fields(tmp_path: Path, keyword: str):
    def tagged(tag: str, *fields: str) -> dict:
        schema = _requires("kind", *fields)
        schema["properties"]["kind"] = {keyword: [tag] if keyword == "enum" else tag}
        return schema

    client = {"oneOf": [tagged("retail", "id"), tagged("wholesale")]}
    _write(tmp_path, "c", {"/x": client})
    _write(tmp_path, "p", {"/x": tagged("retail")})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["id"]})


def test_untyped_provider_can_return_objects_and_arrays(tmp_path: Path):
    client = {"oneOf": [_requires("id"), _array(_requires("code"))]}
    _write(tmp_path, "c", {"/x": client})
    _write(tmp_path, "p", {"/x": {"properties": {}, "items": _object("code")}})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["id"]})


def test_encoded_item_pointer(tmp_path: Path):
    ref = {"$ref": "#/components/schemas/%49tem"}
    _write(tmp_path, "c", {"/x": _array(ref)}, _requires("id"))
    _write(tmp_path, "p", {"/x": _array(_object())})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["[].id"]})


def test_unconstrained_boolean_item(tmp_path: Path):
    _write(tmp_path, "c", {"/x": _array(_requires("id"))})
    _write(tmp_path, "p", {"/x": {"type": "array", "minItems": 1, "items": True}})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["[].id"]})


def test_reference_siblings_in_openapi_30(tmp_path: Path):
    provider = {"oneOf": [{**_ITEM, "type": "object"}, _object("id")]}
    _write(tmp_path, "p", {"/x": provider}, _STRING, "3.0.3")
    _write(tmp_path, "c", {"/x": _requires("id")}, version="3.0.3")
    issue, = _check(tmp_path, "c").issues
    assert "Type mismatch" in issue.detail and "string" in issue.detail


def test_integer_intersects_number(tmp_path: Path):
    provider = {"allOf": [{"type": "number"}, {"type": "integer"}]}
    _write(tmp_path, "p", {"/x": provider})
    _write(tmp_path, "c", {"/x": _STRING})
    issue, = _check(tmp_path, "c").issues
    assert "Type mismatch" in issue.detail and "integer" in issue.detail


@pytest.mark.parametrize(
    "branch",
    [
        {**_object(), "additionalProperties": False, "required": ["other"]},
        {**_object(), "additionalProperties": False},
    ],
)
def test_unreachable_provider_alternative(tmp_path: Path, branch: dict):
    _write(tmp_path, "c", {"/x": _requires("id")})
    _write(tmp_path, "p", {"/x": {"oneOf": [branch, _object("id")]}})
    _assert_report(_check(tmp_path, "c"), {})


@pytest.mark.parametrize("require_id", [False, True])
def test_one_of_closed_subset(tmp_path: Path, require_id: bool):
    narrow = {"properties": {"tag": {}}, "additionalProperties": False}
    wide = {"properties": {"tag": {}, "id": {}}, "additionalProperties": False}
    if require_id:
        wide["required"] = ["id"]
    provider = {"type": "object", "properties": {"id": {}}, "oneOf": [narrow, wide]}
    _write(tmp_path, "c", {"/x": {"type": "object", "required": ["id"]}})
    _write(tmp_path, "p", {"/x": provider})
    expected = {("c", "GET", "/x"): ["id"]} if require_id else {}
    _assert_report(_check(tmp_path, "c"), expected)


def test_one_of_equivalent_client_reference(tmp_path: Path):
    branch = _closed("tag", "string")
    client = {"oneOf": [branch, _ITEM, _closed("id", "string")]}
    _write(tmp_path, "c", {"/x": client}, item=branch)
    _write(tmp_path, "p", {"/x": _object("tag")})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["id"]})


@pytest.mark.parametrize(
    "constraint",
    [
        {"unevaluatedProperties": False, "allOf": [{"additionalProperties": True}]},
        {"additionalProperties": False, "patternProperties": {"^i": _STRING}},
    ],
)
def test_evaluated_keys_across_members(tmp_path: Path, constraint: dict):
    provider = {"allOf": [constraint, _object("id")]}
    _write(tmp_path, "c", {"/x": _requires("id")})
    _write(tmp_path, "p", {"/x": provider})
    _assert_report(_check(tmp_path, "c"), {})


def test_forbidden_consumer_child(tmp_path: Path):
    child = {"properties": {"legacy": _requires("x")}}
    client = {"additionalProperties": False, "allOf": [child]}
    _write(tmp_path, "c", {"/x": client})
    _write(tmp_path, "p", {"/x": {"properties": {"legacy": _object()}}})
    _assert_report(_check(tmp_path, "c"), {})


def test_type_error_and_missing_field_share_issue(tmp_path: Path):
    _write(tmp_path, "c", {"/x": _requires("id", "label")})
    _write(tmp_path, "p", {"/x": {"properties": {"label": {"type": "integer"}}}})
    issue, = _check(tmp_path, "c").issues
    assert "Type mismatch" in issue.detail and "integer" in issue.detail
    assert "Missing required properties: {'id'}" in issue.detail


def test_each_provider_tag_can_match_a_different_branch(tmp_path: Path):
    retail = _requires("kind", "id")
    retail["properties"]["kind"] = {"const": "retail"}
    wholesale = _requires("kind", "code")
    wholesale["properties"]["kind"] = {"const": "wholesale"}
    _write(tmp_path, "c", {"/x": {"oneOf": [retail, wholesale]}})
    for fields, expected in [
        (("id", "code"), {}),
        (("code",), {("c", "GET", "/x"): ["id"]}),
    ]:
        provider = _requires("kind", *fields)
        provider["properties"]["kind"] = {"enum": ["retail", "wholesale"]}
        _write(tmp_path, "p", {"/x": provider})
        _assert_report(_check(tmp_path, "c"), expected)


@pytest.mark.parametrize("present", [False, True])
def test_boolean_and_integer_tags_are_distinct(tmp_path: Path, present: bool):
    client = {"type": "object", "required": ["id"]}
    provider = {
        "type": "object",
        "required": ["tag"],
        "oneOf": [{"properties": {"tag": {"const": tag}}} for tag in (True, 1)],
    }
    if present:
        provider["properties"] = {"id": _STRING}
    _write(tmp_path, "c", {"/x": client})
    _write(tmp_path, "p", {"/x": provider})
    _assert_report(_check(tmp_path, "c"), {} if present else {("c", "GET", "/x"): ["id"]})


@pytest.mark.parametrize("second", ["integer", "boolean"])
def test_property_alternatives_match_object_branches(tmp_path: Path, second: str):
    client = {"oneOf": [_closed("id", kind) for kind in ("string", "integer")]}
    provider = _requires("id")
    provider["properties"]["id"] = {"oneOf": [_STRING, {"type": second}]}
    _write(tmp_path, "c", {"/x": client})
    _write(tmp_path, "p", {"/x": provider})
    report = _check(tmp_path, "c")
    if second == "integer":
        _assert_report(report, {})
    else:
        issue, = report.issues
        assert "Type mismatch" in issue.detail and "boolean" in issue.detail


def test_nullable_items_constrained_by_const(tmp_path: Path):
    item = {"type": ["object", "null"]}
    _write(tmp_path, "c", {"/x": _array({**item, "required": ["id"]})})
    _write(tmp_path, "p", {"/x": _array(item)})
    _assert_report(_check(tmp_path, "c"), {("c", "GET", "/x"): ["[].id"]})
    _write(tmp_path, "p", {"/x": _array({**item, "const": None})})
    _assert_report(_check(tmp_path, "c"), {})


def test_equivalent_integer_constants(tmp_path: Path):
    _write(tmp_path, "c", {"/x": {"type": "integer", "const": 0}})
    _write(tmp_path, "p", {"/x": {"type": "integer", "const": 0.0}})
    _assert_report(_check(tmp_path, "c"), {})


def test_yaml_string_enum_date(tmp_path: Path):
    schema = {"type": "string", "enum": ["2026-04-05"]}
    _write(tmp_path, "c", {"/x": schema})
    _write(tmp_path, "p", {"/x": schema})
    raw = (tmp_path / "p.json").read_text()
    (tmp_path / "p.yaml").write_text(raw.replace('"2026-04-05"', "2026-04-05"))
    provider = ServiceManifest(name="p", api_spec="p.yaml")
    _assert_report(check_compatibility(provider, [_client("c")], tmp_path), {})


def test_yaml_example_required_list(tmp_path: Path, monkeypatch):
    operation = _operation("200", _object("id"))
    media = operation["responses"]["200"]["content"]["application/json"]
    media["example"] = {"required": [{}]}
    spec = {"openapi": "3.1.0", "paths": {"/x": {"get": operation}}}
    (tmp_path / "p.yaml").write_text(json.dumps(spec))
    _write(tmp_path, "c", {"/x": _requires("id")})
    provider = ServiceManifest(name="p", api_spec="p.yaml")
    _assert_report(check_compatibility(provider, [_client("c")], tmp_path), {})

    writer = Mock(wait_closed=AsyncMock())
    monkeypatch.setattr(asyncio, "open_connection", AsyncMock(return_value=(None, writer)))
    probe = AsyncMock(return_value=Mock(reachable=True, status_code=200))
    monkeypatch.setattr("baton.compat._probe_endpoint", probe)
    result = asyncio.run(validate_service_runtime("local", 1234, "p.yaml", tmp_path))
    assert result.compatible and result.probed_endpoints == 1
    probe.assert_awaited_once_with("local", 1234, "/x", "GET", 5.0)
