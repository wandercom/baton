"""Response field removal through the manifest compatibility checker."""

import ast
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from baton.compat import CompatReport, check_compatibility
from baton.schemas import DependencySpec, ServiceManifest
from tests.test_compat_contract_edges import _contract, _operation

STRING = {"type": "string"}
INTEGER = {"type": "integer"}
ITEM = {"$ref": "#/components/schemas/Item"}


def _object(**fields):
    return {"type": "object", "properties": fields}


def _requires(**fields):
    return {**_object(**fields), "required": list(fields)}


def _closed(**fields):
    return {**_object(**fields), "additionalProperties": False}


def _array(item):
    return {"type": "array", "minItems": 1, "items": item}


def _paths(route, schema):
    method, status = ("post", "201") if route == "/rows" else ("get", "200")
    return {route: {method: _operation(status, schema)}}


def _spec(schema, route="/x", schemas=None, version="3.1.0"):
    spec = {"openapi": version, "paths": _paths(route, schema)}
    if schemas:
        spec["components"] = {"schemas": schemas}
    return spec


def _linked(item, route="/x"):
    return _spec(_array(ITEM), route, {"Item": item})


def _client(name, dependency="p", suffix=".json"):
    dep = DependencySpec(name=dependency, expected_api=name + suffix if suffix else "")
    return ServiceManifest(name=name, dependencies=[dep])


def _read(tmp_path, actual, **expected):
    for name, document in {"p": actual, **expected}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(document))
    provider = ServiceManifest(name="p", api_spec="p.json")
    return check_compatibility(provider, [_client(name) for name in expected], tmp_path)


def _assert_report(report: CompatReport, missing: dict):
    assert report.compatible is (not missing)
    assert len(report.issues) == len(missing)
    seen = set()
    for issue in report.issues:
        key = (issue.consumer, issue.method, issue.path)
        assert key not in seen
        seen.add(key)
        assert (issue.provider, issue.severity) == ("p", "error")
        # Read individual elements before a set literal can collapse duplicates.
        prefix, separator, fields = issue.detail.partition(": ")
        assert (prefix, separator) == ("Missing required properties", ": ")
        node = ast.parse(fields, mode="eval").body
        assert isinstance(node, (ast.Set, ast.List, ast.Tuple))
        assert sorted(ast.literal_eval(e) for e in node.elts) == sorted(missing[key])
    assert seen == set(missing)


@pytest.mark.parametrize("version, closure", [
    ("3.1.0", "unevaluatedProperties"),
    ("3.0.3", "additionalProperties"),
])
def test_last_property(tmp_path: Path, version, closure):
    required = _requires(id=STRING)
    clients = {
        "c": _spec(required, version=version),
        "d": _spec({"allOf": [required]}, version=version),
    }

    def read(properties):
        actual = _spec({"properties": properties, closure: False}, version=version)
        return _read(tmp_path, actual, **clients)

    before = read({"id": STRING})
    removed = read({})
    restored = read({"id": STRING})
    _assert_report(before, {})
    _assert_report(removed, {(name, "GET", "/x"): {"id"} for name in clients})
    _assert_report(restored, {})


@pytest.mark.parametrize("closure", ["additionalProperties", "unevaluatedProperties"])
def test_direct_last_field_removal(tmp_path: Path, closure):
    actual = _spec({"properties": {}, closure: False})
    report = _read(tmp_path, actual, c=_spec(_requires(id=STRING)))
    _assert_report(report, {("c", "GET", "/x"): {"id"}})


def test_combined_requirements_across_array_levels(tmp_path: Path):
    expected = {"allOf": [{"required": ["id"]}, {"required": ["tag", "id"]}]}
    actual = {"allOf": [_object(tag=STRING), _object(extra=STRING)]}
    client = _spec(_requires(rows=_array(_array(expected))), "/box")
    provider = _spec(_object(rows=_array(_array(actual))), "/box")
    report = _read(tmp_path, provider, c=client)
    _assert_report(report, {("c", "GET", "/box"): {"rows[][].id"}})


@pytest.mark.parametrize("keep_label", [False, True])
def test_common_requirement_in_referenced_alternatives(tmp_path: Path, keep_label):
    clients = {"c": _linked({"oneOf": [_requires(id=STRING), _requires(id=INTEGER)]})}
    fields = {"id": STRING}
    if keep_label:
        clients["d"] = _linked(_requires(label=STRING))
        fields["label"] = STRING
    original = _spec(_array(_closed(**fields)))
    before = _read(tmp_path, original, **clients)
    removed = _read(tmp_path, _spec(_array(_closed(label=STRING))), **clients)
    restored = _read(tmp_path, original, **clients)
    _assert_report(before, {})
    _assert_report(removed, {("c", "GET", "/x"): {"[].id"}})
    _assert_report(restored, {})


def _choices(second):
    first = {**_requires(id=STRING), "additionalProperties": False}
    other = {**_requires(**{second: INTEGER}), "additionalProperties": False}
    return _spec(_array({"oneOf": [first, other]}))


def test_only_second_provider_alternative_loses_id(tmp_path: Path):
    client = _linked(_requires(id={}))
    before = _read(tmp_path, _choices("id"), c=client)
    changed = _read(tmp_path, _choices("other"), c=client)
    restored = _read(tmp_path, _choices("id"), c=client)
    _assert_report(before, {})
    _assert_report(changed, {("c", "GET", "/x"): {"[].id"}})
    _assert_report(restored, {})


def test_alternatives_can_match_different_client_branches(tmp_path: Path):
    client = _linked({"oneOf": [_requires(id={}), _requires(other={})]})
    _assert_report(_read(tmp_path, _choices("other"), c=client), {})


def test_impossible_closed_alternative_cannot_lose_id(tmp_path: Path):
    actual = {
        "type": "object",
        "required": ["kind"],
        "properties": {"kind": STRING, "id": {}},
        "oneOf": [
            {"required": ["id"]},
            {"properties": {"kind": INTEGER}, "additionalProperties": False},
        ],
    }
    client = _spec({"type": "object", "required": ["id"]})
    _assert_report(_read(tmp_path, _spec(actual), c=client), {})


@pytest.mark.parametrize("fields, missing", [
    ({"data": _object()}, {'["data.id"]', "data.id"}),
    ({"data": _object(), "data.id": STRING}, {"data.id"}),
    ({"data": _object(id=STRING)}, {'["data.id"]'}),
])
def test_literal_and_nested_paths(tmp_path: Path, fields, missing):
    full = {"data": _requires(id=STRING), "data.id": STRING}
    client = _spec(_requires(**full), "/box")
    _assert_report(_read(tmp_path, _spec(_object(**full), "/box"), c=client), {})
    report = _read(tmp_path, _spec(_object(**fields), "/box"), c=client)
    _assert_report(report, {("c", "GET", "/box"): missing})


@pytest.mark.parametrize("recursive", [False, True])
def test_repeated_local_references(tmp_path: Path, recursive):
    box = _requires(buyer=ITEM, order=ITEM)
    actual = _object()
    expected = _requires(id=STRING)
    if recursive:
        actual["properties"]["next"] = ITEM
        expected["properties"]["next"] = ITEM
    provider = _spec(box, "/box", {"Item": actual})
    client = _spec(box, "/box", {"Item": expected})
    report = _read(tmp_path, provider, c=client)
    _assert_report(report, {("c", "GET", "/box"): {"buyer.id", "order.id"}})


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("typed", [False, True])
def test_closed_item_cannot_borrow_allof_property(tmp_path: Path, linked, typed):
    def rows(item):
        return _linked(item, "/rows") if linked else _spec(_array(item), "/rows")

    client = rows(_requires(id=STRING))
    item = {**_closed(), "allOf": [_object(id=STRING)]}
    if not typed:
        del item["type"]
    removed = _read(tmp_path, rows(item), c=client)
    item["properties"]["id"] = STRING
    restored = _read(tmp_path, rows(item), c=client)
    _assert_report(removed, {("c", "POST", "/rows"): {"[].id"}})
    _assert_report(restored, {})


@pytest.mark.parametrize("item, missing", [
    (_closed(), {("c", "POST", "/rows"): {"[].id"}}),
    ({"type": "null"}, {}),
])
def test_nullable_item_requirements(tmp_path: Path, item, missing):
    client = {"type": ["object", "null"], "required": ["id"]}
    report = _read(tmp_path, _spec(_array(item), "/rows"), c=_spec(_array(client), "/rows"))
    _assert_report(report, missing)


def test_local_alternatives_in_each_document(tmp_path: Path):
    schema = _array({"oneOf": [ITEM, {"$ref": "#/components/schemas/Other"}]})
    client = _spec(schema, schemas={"Item": _requires(id=STRING), "Other": _requires(id=INTEGER)})
    actual = _spec(schema, schemas={"Item": _closed(id=STRING), "Other": _closed(other=INTEGER)})
    _assert_report(_read(tmp_path, actual, c=client), {("c", "GET", "/x"): {"[].id"}})


def test_missing_response_schema_is_ignored(tmp_path: Path):
    actual = _spec({})
    del actual["paths"]["/x"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    _assert_report(_read(tmp_path, actual, c=_spec(_requires(id=STRING))), {})


def test_explicit_empty_properties_without_types(tmp_path: Path):
    report = _read(tmp_path, _spec({"properties": {}}), c=_spec({"required": ["id"]}))
    _assert_report(report, {("c", "GET", "/x"): {"id"}})


@pytest.mark.parametrize("quoted_client", [False, True])
def test_yaml_field_spelling(tmp_path: Path, quoted_client):
    names = ["on", "17", "2026-04-05"]

    def document(quoted, fields):
        keys = [json.dumps(name) if quoted else name for name in fields]
        properties = ", ".join(key + ": {type: string}" for key in keys)
        required = ", ".join(keys)
        return f"""openapi: 3.1.0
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
                required: [data]
                properties:
                  data:
                    type: object
                    required: [{required}]
                    properties: {{{properties}}}
"""

    (tmp_path / "c.yaml").write_text(document(quoted_client, names))
    provider = ServiceManifest(name="p", api_spec="p.yaml")

    def read(fields):
        (tmp_path / "p.yaml").write_text(document(not quoted_client, fields))
        return check_compatibility(provider, [_client("c", suffix=".yaml")], tmp_path)

    before = read(names)
    removed = read([])
    restored = read(names)
    _assert_report(before, {})
    _assert_report(removed, {("c", "GET", "/flags"): {"data." + name for name in names}})
    _assert_report(restored, {})


def _write_routes(path, fields, client=False):
    paths = {}
    schemas = {}
    for route, names in fields.items():
        item = _object(**{name: STRING for name in sorted(names)})
        if client and names:
            item["required"] = sorted(names)
        if route == "/box":
            schema = _requires(data=item)
        elif route == "/rows":
            schema = _array(item)
        elif route == "/linked":
            schemas["Item"] = item
            schema = _array(ITEM)
        else:
            schema = item
        paths.update(_paths(route, schema))
    return _contract(path, paths, schemas)


@pytest.mark.parametrize("seed", range(10))
def test_contract_edits(tmp_path: Path, seed):
    rng = random.Random(seed)
    routes = {
        "/flat": ("GET", ""),
        "/box": ("GET", "data."),
        "/rows": ("POST", "[]."),
        "/linked": ("GET", "[]."),
    }
    offered = {route: {"code", "tag", "spare"} for route in routes}
    initial = {"c": {"code"}, "d": {"tag"}, "e": {"code", "tag"}}
    required = {
        name: {route: fields.copy() for route in routes}
        for name, fields in initial.items()
    }
    order = list(initial)
    attached = {name: _client(name) for name in order}
    active = set(order)
    provider = ServiceManifest(name="p", api_spec="p.json")

    observations = []

    def record():
        _write_routes(tmp_path / "p.json", offered)
        missing = {}
        for name in order:
            _write_routes(tmp_path / f"{name}.json", required[name], client=True)
            if name in active:
                for route, (method, prefix) in routes.items():
                    lost = required[name][route] - offered[route]
                    if lost:
                        missing[name, method, route] = {prefix + field for field in lost}
        report = check_compatibility(provider, [attached[n] for n in order], tmp_path)
        observations.append((report, missing))

    record()
    for cycle in range(5):
        targets = list(routes)
        first = targets.pop(cycle % len(routes))
        rng.shuffle(targets)
        targets.insert(0, first)
        name, other = rng.sample(order, 2)
        field = rng.choice(["code", "tag"])
        for route in targets[:2]:
            offered[route].remove(field)
            record()
        offered[targets[0]].remove("tag" if field == "code" else "code")
        record()
        attached[name] = _client(name, dependency="unrelated")
        active.remove(name)
        record()
        attached[other] = _client(other, suffix="")
        active.remove(other)
        record()
        order.reverse()
        record()
        route = targets[1]
        remaining, = active
        current = required[remaining][route]
        current.symmetric_difference_update({field})
        record()
        for client in (name, other):
            attached[client] = _client(client)
            active.add(client)
        record()
        offered[route].discard("nonexistent")
        record()
        for target in targets[:2]:
            offered[target].update({"code", "tag"})
        record()

    assert len(observations) == 51
    for report, missing in observations:
        _assert_report(report, missing)


def test_retry_and_concurrent_reads(tmp_path: Path):
    provider = ServiceManifest(name="p", api_spec="p.json")
    clients = [_client("c"), _client("d")]
    files = {
        "p.json": json.dumps(_linked(_closed(tag=STRING), "/linked")),
        "c.json": json.dumps(_linked(_requires(code=STRING), "/linked")),
        "d.json": json.dumps(_linked(_requires(code=STRING), "/linked")),
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content)
    manifests = [provider, *clients]
    original = [manifest.model_dump() for manifest in manifests]

    def read():
        return check_compatibility(provider, clients, tmp_path)

    def snapshot():
        return [m.model_dump() for m in manifests], {
            name: (tmp_path / name).read_text() for name in files
        }

    barrier = Barrier(2)

    def simultaneous():
        barrier.wait()
        return read()

    reports = [read(), read()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(simultaneous) for _ in range(2)]
        reports.extend(future.result() for future in futures)
    complete = snapshot()
    second = tmp_path / "d.json"
    second.write_text('{"paths":')
    with pytest.raises(json.JSONDecodeError):
        read()
    interrupted = snapshot()
    second.write_text(files["d.json"])
    reports.append(read())
    repaired = snapshot()
    restored = json.dumps(_linked(_closed(code=STRING, tag=STRING), "/linked"))
    (tmp_path / "p.json").write_text(restored)
    fresh = [read(), read()]

    assert complete == repaired == (original, files)
    assert interrupted == (original, {**files, "d.json": '{"paths":'})
    assert snapshot() == (original, {**files, "p.json": restored})
    assert len({id(report) for report in reports + fresh}) == 7
    for report in fresh:
        _assert_report(report, {})
    for report in reports:
        _assert_report(report, {(name, "GET", "/linked"): {"[].code"} for name in ("c", "d")})
