"""Regression tests for OpenAPI comparisons and HTTP probes."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

from baton.compat import _probe_endpoint, check_compatibility, validate_service_runtime
from baton.schemas import DependencySpec, ServiceManifest


def _contract(path: Path, paths: dict, schemas: dict | None = None) -> str:
    spec = {"openapi": "3.0.0", "paths": paths}
    if schemas:
        spec["components"] = {"schemas": schemas}
    path.write_text(json.dumps(spec))
    return path.name


def _operation(status: str, schema: dict) -> dict:
    response = {
        "description": "Success",
        "content": {"application/json": {"schema": schema}},
    }
    return {"responses": {status: response}}


def _compare(tmp_path: Path, actual: str, expected: str, *others: DependencySpec):
    provider = ServiceManifest(name="catalog", api_spec=actual)
    consumer = ServiceManifest(
        name="viewer",
        dependencies=[*others, DependencySpec(name="catalog", expected_api=expected)],
    )
    return check_compatibility(provider, [consumer], tmp_path)


def test_unrelated_dependency_is_ignored(tmp_path: Path):
    get = _operation("200", {"type": "string"})
    catalog = _contract(tmp_path / "catalog.json", {"/items": {"get": get}})
    other = _contract(tmp_path / "other.json", {"/events": {"get": get}})

    report = _compare(tmp_path, catalog, catalog, DependencySpec(name="events", expected_api=other))

    assert report.compatible
    assert report.issues == []


def test_catalog_mismatch_after_unrelated_dependency(tmp_path: Path):
    get = _operation("200", {"type": "string"})
    other = _contract(tmp_path / "other.json", {"/events": {"get": get}})
    actual = _contract(
        tmp_path / "catalog.json", {"/items": {"get": _operation("200", {"type": "integer"})}}
    )
    expected = _contract(tmp_path / "expected.json", {"/items": {"get": get}})

    report = _compare(tmp_path, actual, expected, DependencySpec(name="events", expected_api=other))

    assert not report.compatible
    issue, = report.issues
    assert (issue.severity, issue.path, issue.method) == ("error", "/items", "GET")
    assert "Type mismatch" in issue.detail


def test_path_parameters_are_not_methods(tmp_path: Path):
    get = _operation("200", {"type": "string"})
    parameter = {"name": "filter", "in": "query", "schema": {"type": "string"}}
    actual = _contract(tmp_path / "actual.json", {"/items": {"get": get}})
    expected = _contract(
        tmp_path / "expected.json", {"/items": {"parameters": [parameter], "get": get}}
    )

    report = _compare(tmp_path, actual, expected)

    assert report.compatible
    assert report.issues == []


def test_get_mismatch_on_path_with_parameters(tmp_path: Path):
    get = _operation("200", {"type": "string"})
    parameter = {"name": "filter", "in": "query", "schema": {"type": "string"}}
    actual = _contract(
        tmp_path / "actual.json", {"/items": {"get": _operation("200", {"type": "integer"})}}
    )
    expected = _contract(
        tmp_path / "expected.json", {"/items": {"parameters": [parameter], "get": get}}
    )

    report = _compare(tmp_path, actual, expected)

    assert not report.compatible
    issue, = report.issues
    assert (issue.severity, issue.path, issue.method) == ("error", "/items", "GET")
    assert "Type mismatch" in issue.detail


def test_201_only_schema_mismatch(tmp_path: Path):
    actual = _contract(
        tmp_path / "actual.json", {"/items": {"post": _operation("201", {"type": "integer"})}}
    )
    expected = _contract(
        tmp_path / "expected.json", {"/items": {"post": _operation("201", {"type": "string"})}}
    )

    report = _compare(tmp_path, actual, expected)

    assert not report.compatible
    issue, = report.issues
    assert (issue.severity, issue.path, issue.method) == ("error", "/items", "POST")
    assert "Type mismatch" in issue.detail


def test_local_refs_resolve_in_each_contract(tmp_path: Path):
    paths = {"/items": {"get": _operation("200", {"$ref": "#/components/schemas/Item"})}}
    actual = _contract(tmp_path / "actual.json", paths, {"Item": {"type": "integer"}})
    expected = _contract(tmp_path / "expected.json", paths, {"Item": {"type": "string"}})

    report = _compare(tmp_path, actual, expected)

    assert not report.compatible
    issue, = report.issues
    assert (issue.severity, issue.path, issue.method) == ("error", "/items", "GET")
    assert "Type mismatch" in issue.detail


def test_missing_path_reports_each_method(tmp_path: Path):
    operation = _operation("200", {"type": "string"})
    actual = _contract(tmp_path / "actual.json", {})
    expected = _contract(
        tmp_path / "expected.json", {"/items": {"get": operation, "post": operation}}
    )

    report = _compare(tmp_path, actual, expected)

    assert not report.compatible
    assert sorted((i.severity, i.path, i.method) for i in report.issues) == [
        ("error", "/items", "GET"),
        ("error", "/items", "POST"),
    ]


def _fake_connections(monkeypatch, response: bytes):
    requests = []

    async def connect(host, port):
        reader = asyncio.StreamReader()
        reader.feed_data(response)
        reader.feed_eof()
        writer = Mock(spec=asyncio.StreamWriter)
        writer.write.side_effect = requests.append
        return reader, writer

    monkeypatch.setattr(asyncio, "open_connection", connect)
    return requests


def test_probe_sends_post_and_parses_status_without_reason(monkeypatch):
    requests = _fake_connections(monkeypatch, b"HTTP/1.1 201\r\n\r\n")

    probe = asyncio.run(_probe_endpoint("service.invalid", 8000, "/items", "post", 1))

    assert requests[0].splitlines()[0] == b"POST /items HTTP/1.1"
    assert probe.reachable
    assert probe.status_code == 201


def test_runtime_rejects_method_not_allowed(tmp_path: Path, monkeypatch):
    contract = _contract(
        tmp_path / "service.json", {"/items": {"post": _operation("201", {"type": "string"})}}
    )
    requests = _fake_connections(monkeypatch, b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")

    result = asyncio.run(validate_service_runtime("service.invalid", 8000, contract, tmp_path))

    assert requests[0].splitlines()[0] == b"POST /items HTTP/1.1"
    assert result.reachable
    assert result.probed_endpoints == 1
    assert not result.compatible
    issue, = result.issues
    assert (issue.severity, issue.path, issue.method) == ("error", "/items", "POST")
    assert "405" in issue.detail
