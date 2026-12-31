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


@pytest.mark.parametrize("minimum", [0, 1])
def test_closed_alternative_must_meet_parent_minimum(tmp_path: Path, minimum):
    actual = {
        "type": "object",
        "properties": {"id": {}},
        "minProperties": minimum,
        "oneOf": [{"required": ["id"]}, {"additionalProperties": False}],
    }
    client = _spec({"type": "object", "required": ["id"]})
    report = _read(tmp_path, _spec(actual), c=client)
    _assert_report(report, {} if minimum else {("c", "GET", "/x"): {"id"}})


@pytest.mark.parametrize("required", [False, True])
def test_closed_alternative_must_allow_required_descendant(tmp_path: Path, required):
    actual = {
        "type": "object",
        "properties": {"id": {}, "data": {"type": "object", "required": ["tag"]}},
        "oneOf": [
            {"required": ["id"]},
            {
                "properties": {"data": {"additionalProperties": False}},
                "additionalProperties": False,
            },
        ],
    }
    if required:
        actual["required"] = ["data"]
    client = _spec({"type": "object", "required": ["id"]})
    report = _read(tmp_path, _spec(actual), c=client)
    _assert_report(report, {} if required else {("c", "GET", "/x"): {"id"}})


@pytest.mark.parametrize("alternative", [
    {"properties": {"tag": {}}, "unevaluatedProperties": False},
    {"additionalProperties": False, "properties": {"id": {}, "tag": {}}},
    {"maxProperties": 1},
    {"maxProperties": 2, "required": ["a", "b", "c"]},
])
def test_property_limits_after_combining_alternatives(tmp_path: Path, alternative):
    actual = {
        **_object(id={}, tag={}),
        "allOf": [{"minProperties": 1}, {"minProperties": 2.0}],
        "oneOf": [{"required": ["id"]}, alternative],
    }
    client = _spec({"type": "object", "required": ["id"]})
    _assert_report(_read(tmp_path, _spec(actual), c=client), {})


@pytest.mark.parametrize("alternative", [
    {"const": {}},
    {"enum": [{}]},
    {"additionalProperties": {"allOf": [False]}},
    {"unevaluatedProperties": {"oneOf": [False]}},
    {"additionalProperties": ITEM},
    {"patternProperties": {"^x": False}, "additionalProperties": False},
    {"patternProperties": {"^id$": {}}, "additionalProperties": False},
])
def test_minimum_excludes_alternatives_allowing_only_empty_objects(tmp_path: Path, alternative):
    actual = {
        **_object(id={}),
        "minProperties": 1,
        "oneOf": [{"required": ["id"]}, alternative],
    }
    client = _spec({"type": "object", "required": ["id"]})
    report = _read(tmp_path, _spec(actual, schemas={"Item": False}), c=client)
    _assert_report(report, {})


@pytest.mark.parametrize("alternative", [
    {"enum": [{}, {"a": 1, "b": 2}]},
    {"patternProperties": {"^a$": {}, "^b$": {}}, "additionalProperties": False},
    {"properties": {"a": {}, "b": {}}, "additionalProperties": False},
    {"patternProperties": {"^a": {}}, "unevaluatedProperties": False},
    {"additionalProperties": {}},
])
def test_alternative_can_meet_minimum_without_id(tmp_path: Path, alternative):
    actual = {
        **_object(id={}),
        "minProperties": 2,
        "oneOf": [{"required": ["id"]}, alternative],
    }
    client = _spec({"type": "object", "required": ["id"]})
    _assert_report(_read(tmp_path, _spec(actual), c=client), {("c", "GET", "/x"): {"id"}})


@pytest.mark.parametrize("kind", ["object", ["object", "null"], None])
def test_referenced_descendant_can_have_a_non_object_value(tmp_path: Path, kind):
    item = {"required": ["tag"]}
    if kind:
        item["type"] = kind
    actual = {
        "type": "object",
        "required": ["data"],
        "properties": {"data": _array(ITEM), "id": {}},
        "oneOf": [
            {"required": ["id"]},
            _closed(data=_array({"additionalProperties": False})),
        ],
    }
    client = _spec({"type": "object", "required": ["id"]})
    report = _read(tmp_path, _spec(actual, schemas={"Item": item}), c=client)
    _assert_report(report, {} if kind == "object" else {("c", "GET", "/x"): {"id"}})


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("constraint", [
    {"required": ["id"]},
    {"minProperties": 1},
    {"minProperties": 1, "allOf": [_object(id={})]},
])
def test_only_closed_declaration_still_reports_missing_field(tmp_path: Path, array, constraint):
    actual = {**_closed(), **constraint}
    client = {"type": "object", "required": ["id"]}
    if array:
        actual, client = _array(actual), _array(client)
    report = _read(tmp_path, _spec(actual), c=_spec(client))
    _assert_report(report, {("c", "GET", "/x"): {"[].id" if array else "id"}})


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


@pytest.mark.parametrize("cat, dog", [
    ({"const": "cat"}, {"const": "dog"}),
    ({"enum": ["cat", "kitten"]}, {"enum": ["dog"]}),
])
def test_discriminator_selects_applicable_requirements(tmp_path: Path, cat, dog):
    client = _spec({"oneOf": [_requires(kind=cat, id={}), _requires(kind=dog)]})
    actual = _requires(kind={"const": "cat"})
    removed = _read(tmp_path, _spec(actual), c=client)
    restored = _read(tmp_path, _spec(_requires(kind=cat, id=STRING)), c=client)
    other = _read(tmp_path, _spec(_requires(kind=dog)), c=client)

    _assert_report(removed, {("c", "GET", "/x"): {"id"}})
    _assert_report(restored, {})
    _assert_report(other, {})


def test_omitted_items_still_allow_objects(tmp_path: Path):
    client = _linked(_requires(id=STRING))
    removed = _read(tmp_path, _spec({"type": "array", "minItems": 1}), c=client)
    empty = _read(tmp_path, _spec({"type": "array", "maxItems": 0}), c=client)
    restored = _read(tmp_path, _spec(_array(_closed(id=STRING))), c=client)

    _assert_report(removed, {("c", "GET", "/x"): {"[].id"}})
    _assert_report(empty, {})
    _assert_report(restored, {})


@pytest.mark.parametrize("resource", [False, True])
def test_anchor_in_each_array_resource(tmp_path: Path, resource):
    def document(item):
        rows = _array({"$ref": "#Item"})
        rows["$defs"] = {"Row": {"$anchor": "Item", **item}}
        if resource:
            rows["$id"] = "https://example.invalid/rows"
        decoy = {"$id": "https://example.invalid/other", "$anchor": "Item", **_closed()}
        return _spec(ITEM, schemas={"Other": decoy, "Item": rows})

    client = document(_requires(id=STRING))
    removed = _read(tmp_path, document(_closed()), c=client)
    restored = _read(tmp_path, document(_closed(id=STRING)), c=client)

    _assert_report(removed, {("c", "GET", "/x"): {"[].id"}})
    _assert_report(restored, {})


def test_oneof_excludes_empty_object_on_both_sides(tmp_path: Path):
    exclusive = _spec({"oneOf": [_closed(id={}), _closed()]})
    offered = _read(tmp_path, exclusive, c=_spec(_requires(id={})))
    removed = _read(tmp_path, _spec(_closed()), c=exclusive)
    restored = _read(tmp_path, _spec(_closed(id=STRING)), c=exclusive)

    _assert_report(offered, {})
    _assert_report(removed, {("c", "GET", "/x"): {"id"}})
    _assert_report(restored, {})


@pytest.mark.parametrize("version", ["3.0.3", "3.1.0"])
def test_reference_siblings_follow_document_version(tmp_path: Path, version):
    consumer = _spec({**ITEM, "required": ["id"]}, schemas={"Item": _object()}, version=version)
    provider = _spec(
        {**ITEM, "additionalProperties": False},
        schemas={"Item": _object(id=STRING)}, version=version,
    )
    expected = {("c", "GET", "/x"): {"id"}} if version == "3.1.0" else {}
    _assert_report(_read(tmp_path, _spec(_object()), c=consumer), expected)
    _assert_report(_read(tmp_path, provider, c=_spec(_requires(id=STRING))), expected)


@pytest.mark.parametrize("closure", ["additionalProperties", "unevaluatedProperties"])
def test_pattern_evaluates_declared_property_before_closure(tmp_path: Path, closure):
    client = _spec(_requires(id=STRING))

    def read(pattern):
        rule = {"patternProperties": {pattern: STRING}, closure: False}
        return _read(tmp_path, _spec({"allOf": [_object(id=STRING), rule]}), c=client)

    _assert_report(read("^i"), {})
    _assert_report(read("^I"), {("c", "GET", "/x"): {"id"}})


def test_string_requirements_do_not_apply_to_untyped_provider(tmp_path: Path):
    client = _spec({"type": "string", "required": ["id"]})
    _assert_report(_read(tmp_path, _spec({"properties": {}}), c=client), {})


@pytest.mark.parametrize("reverse", [False, True])
def test_grouped_operation_keeps_type_and_missing_fields(tmp_path: Path, reverse):
    (tmp_path / "p.json").write_text(json.dumps(_spec(_object())))
    (tmp_path / "fields.json").write_text(json.dumps(_spec(_requires(id=STRING))))
    (tmp_path / "type.json").write_text(json.dumps(_spec(STRING)))
    dependencies = [
        DependencySpec(name="p", expected_api="fields.json"),
        DependencySpec(name="p", expected_api="type.json"),
    ]
    if reverse:
        dependencies.reverse()
    consumer = ServiceManifest(name="c", dependencies=dependencies)
    provider = ServiceManifest(name="p", api_spec="p.json")

    report = check_compatibility(provider, [consumer], tmp_path)

    assert not report.compatible
    issue, = report.issues
    assert (issue.consumer, issue.provider, issue.method, issue.path) == ("c", "p", "GET", "/x")
    assert issue.severity == "error"
    assert "Type mismatch: expected 'string', got 'object'" in issue.detail
    assert "Missing required properties: {'id'}" in issue.detail


def test_enum_values_use_separate_client_alternatives(tmp_path: Path):
    client = _spec({"oneOf": [
        _requires(kind={"const": "cat"}, id={}),
        _requires(kind={"const": "dog"}),
    ]})
    kind = {"enum": ["cat", "dog"]}
    removed = _read(tmp_path, _spec(_requires(kind=kind)), c=client)
    restored = _read(tmp_path, _spec(_requires(kind=kind, id=STRING)), c=client)

    _assert_report(removed, {("c", "GET", "/x"): {"id"}})
    _assert_report(restored, {})


def test_client_oneof_rejects_two_simultaneous_matches(tmp_path: Path):
    client = _spec({"oneOf": [_requires(id={}), _requires(other={})]})
    provider = _spec(_requires(id=STRING, other=INTEGER))
    report = _read(tmp_path, provider, c=client)

    assert not report.compatible
    issue, = report.issues
    assert (issue.consumer, issue.path, issue.method, issue.severity) == ("c", "/x", "GET", "error")
    assert "oneOf" in issue.detail


def test_duplicate_empty_alternatives_are_not_valid_choices(tmp_path: Path):
    duplicate = _spec({"oneOf": [_closed(), _closed()]})
    client = _spec(_requires(id={}))
    provider = _spec({"oneOf": [_requires(id={}), _closed(), _closed()]})
    offered = _read(tmp_path, provider, c=client)
    rejected = _read(tmp_path, _spec(_closed()), c=duplicate)

    _assert_report(offered, {})
    assert not rejected.compatible
    issue, = rejected.issues
    assert "oneOf" in issue.detail


def test_integral_enum_preserves_explicit_number_type(tmp_path: Path):
    numbers = _spec({"type": "number"})
    choices = _spec({"type": "number", "enum": [0, -1, 10**60]})
    _assert_report(_read(tmp_path, choices, c=numbers), {})
    _assert_report(_read(tmp_path, numbers, c=choices), {})
    _assert_report(_read(tmp_path, _spec({"const": 1}), c=numbers), {})

    mismatch = _read(tmp_path, _spec(INTEGER), c=numbers)
    assert not mismatch.compatible
    issue, = mismatch.issues
    assert issue.detail == "Type mismatch: expected 'number', got 'integer'"
