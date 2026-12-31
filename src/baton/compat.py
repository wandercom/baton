"""Static compatibility analysis.

Compares expected dependency interfaces against exposed service APIs.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from baton.schemas import ServiceManifest


@dataclass(frozen=True)
class CompatIssue:
    """A single compatibility issue."""

    consumer: str
    provider: str
    path: str
    method: str
    severity: str  # "error" or "warning"
    detail: str


@dataclass
class CompatReport:
    """Result of a compatibility check."""

    compatible: bool = True
    issues: list[CompatIssue] = field(default_factory=list)

    def add(self, issue: CompatIssue) -> None:
        self.issues.append(issue)
        if issue.severity == "error":
            self.compatible = False


def check_compatibility(
    provider: ServiceManifest,
    consumers: list[ServiceManifest],
    base_dir: str | Path = ".",
) -> CompatReport:
    """Check if a provider service is compatible with all consumers.

    For each consumer that depends on the provider:
    1. Load the consumer's expected_api for that dependency.
    2. Load the provider's api_spec.
    3. Verify expected paths/methods exist and schemas are structurally compatible.
    """
    report = CompatReport()
    differences: dict[tuple[str, str, str], _Difference] = {}
    base = Path(base_dir)

    provider_paths = (
        _load_api_paths(base, provider.api_spec) if provider.api_spec else {}
    )

    for consumer in consumers:
        for dep in consumer.dependencies:
            if dep.name != provider.name:
                continue
            if not dep.expected_api:
                continue

            expected_paths = _load_api_paths(base, dep.expected_api)
            _compare_paths(
                consumer.name, provider.name,
                expected_paths, provider_paths, differences,
            )

    for (name, path, method), diff in differences.items():
        detail = diff.error
        if diff.missing:
            fields = ", ".join(repr(path_name) for path_name in sorted(diff.missing))
            detail = f"Missing required properties: {{{fields}}}"
        report.add(CompatIssue(
            consumer=name, provider=provider.name,
            path=path, method=method, severity="error", detail=detail,
        ))
    return report


class _ContractLoader(yaml.SafeLoader):
    """Keep YAML merge handling but preserve scalar spelling in contracts."""

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        if isinstance(node, yaml.ScalarNode):
            return node.value
        return super().construct_object(node, deep=deep)


def _load_api_paths(
    base: Path, spec_path: str
) -> dict[str, dict[str, Any]]:
    """Load OpenAPI paths from a spec file.

    Returns: {path: {METHOD: response_schema_or_None}}
    """
    full_path = base / spec_path
    if not full_path.exists():
        return {}
    with open(full_path) as f:
        if full_path.suffix in (".yaml", ".yml"):
            spec = yaml.load(f, Loader=_ContractLoader)
        else:
            spec = json.load(f)
    if not spec or "paths" not in spec:
        return {}

    result: dict[str, dict[str, Any]] = {}
    for path_str, methods in spec.get("paths", {}).items():
        result[path_str] = {}
        for method, operation in methods.items():
            if method.startswith("x-") or method == "parameters":
                continue
            result[path_str][method.upper()] = _extract_response_schema(
                operation, spec
            )
    return result


def _extract_response_schema(operation: dict, document: dict) -> _Schema | None:
    """Extract the success response schema from an operation."""
    responses = operation.get("responses", {})
    success = responses.get("200") or responses.get("201") or {}
    content = success.get("content", {}).get("application/json", {})
    schema = content.get("schema")
    return _Schema([schema], document) if isinstance(schema, dict) else None


def _compare_paths(
    consumer: str,
    provider: str,
    expected: dict[str, dict[str, Any]],
    actual: dict[str, dict[str, Any]],
    differences: dict[tuple[str, str, str], _Difference],
) -> None:
    """Compare expected paths/methods against actual."""
    for path, methods in expected.items():
        for method, expected_schema in methods.items():
            if path not in actual:
                diff = _Difference(
                    error=f"Path '{path}' expected by {consumer} but not provided by {provider}",
                )
            elif method not in actual[path]:
                diff = _Difference(
                    error=f"{method} {path} expected by {consumer} but not provided by {provider}",
                )
            else:
                actual_schema = actual[path][method]
                if expected_schema is None or actual_schema is None:
                    continue
                diff = _compare_schemas(expected_schema, actual_schema)
            if diff.missing or diff.error:
                key = (consumer, path, method)
                differences.setdefault(key, _Difference()).include(diff)


@dataclass
class _Shape:
    """Constraints that apply together at one location in a response."""

    kind: str | None = None
    required: set[str] = field(default_factory=set)
    properties: dict[str, list[dict]] = field(default_factory=dict)
    items: list[dict] = field(default_factory=list)
    allowed: set[str] | None = None
    sources: frozenset[int] = frozenset()

    def restrict(self, names: set[str]) -> None:
        self.allowed = names if self.allowed is None else self.allowed & names

    def combine(self, other: _Shape) -> _Shape:
        properties = self.properties.copy()
        for name, schemas in other.properties.items():
            properties[name] = properties.get(name, []) + schemas
        result = _Shape(
            kind=self.kind or other.kind,
            required=self.required | other.required,
            properties=properties,
            items=self.items + other.items,
            allowed=self.allowed,
            sources=self.sources | other.sources,
        )
        if other.allowed is not None:
            result.restrict(other.allowed)
        return result


def _intersect(left: list[_Shape], right: list[_Shape]) -> list[_Shape]:
    return [
        a.combine(b)
        for a in left for b in right
        if not a.kind or not b.kind or a.kind == b.kind
    ]


def _resolve(document: dict, ref: str) -> Any:
    """Follow a local JSON pointer without loading external documents."""
    if not ref.startswith("#/"):
        return None
    target: Any = document
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(target, list) and key.isdecimal() and int(key) < len(target):
            target = target[int(key)]
        elif isinstance(target, dict) and key in target:
            target = target[key]
        else:
            return None
    return target


def _expand(
    schema: Any, document: dict, active: frozenset[int] = frozenset(),
) -> list[_Shape]:
    """Distribute conjunction over alternatives, deferring child locations."""
    if schema is False or schema == "false":
        return []
    if not isinstance(schema, dict) or id(schema) in active:
        return [_Shape()]
    active = active | {id(schema)}
    kind = schema.get("type")
    properties = schema.get("properties", {})
    items = schema.get("items")
    shape = _Shape(
        required=set(schema.get("required", [])),
        properties={name: [value] for name, value in properties.items()},
        items=[items] if isinstance(items, dict) else [],
        sources=frozenset({id(schema)}) if schema.keys() - {"$ref"} else frozenset(),
    )
    # additionalProperties only sees declarations in this exact subschema.
    if schema.get("additionalProperties") in (False, "false"):
        shape.restrict(set(properties))
    shapes = [shape]
    if kind:
        kinds = kind if isinstance(kind, list) else [kind]
        shapes = _intersect(shapes, [_Shape(kind=k) for k in kinds])

    target = _resolve(document, schema.get("$ref", ""))
    if isinstance(target, dict):
        shapes = _intersect(shapes, _expand(target, document, active))
    for member in schema.get("allOf", []):
        shapes = _intersect(shapes, _expand(member, document, active))
    if "oneOf" in schema:
        choices = [
            option for member in schema["oneOf"]
            for option in _expand(member, document, active)
        ]
        shapes = _intersect(shapes, choices)

    # unevaluatedProperties also sees declarations in the selected branches.
    if schema.get("unevaluatedProperties") in (False, "false"):
        for option in shapes:
            option.restrict(set(option.properties))
    return shapes


@dataclass
class _Schema:
    parts: list[dict]
    document: dict

    def alternatives(self) -> list[_Shape]:
        shapes = [_Shape()]
        for part in self.parts:
            shapes = _intersect(shapes, _expand(part, self.document))
        return shapes


def _field_path(prefix: str, name: str) -> str:
    if not name or any(char in name for char in '.[]"\\'):
        return f"{prefix}[{json.dumps(name, ensure_ascii=False)}]"
    return f"{prefix}.{name}" if prefix else name


@dataclass
class _Difference:
    missing: set[str] = field(default_factory=set)
    error: str = ""

    def include(self, other: _Difference) -> None:
        self.missing.update(other.missing)
        self.error = self.error or other.error


_Pair = tuple[frozenset[int], frozenset[int]]


def _compare_schemas(
    expected: _Schema,
    actual: _Schema,
    prefix: str = "",
    active: frozenset[_Pair] = frozenset(),
) -> _Difference:
    """Every provider shape must satisfy at least one consumer alternative."""
    result = _Difference()
    choices = expected.alternatives()
    expects_object = any(
        choice.kind == "object" or (choice.kind is None and choice.required)
        for choice in choices
    )
    expects_array = any(choice.kind == "array" for choice in choices)
    for offered in actual.alternatives():
        # An untyped object must not escape its requirements through a
        # nullable client's null branch.
        offered_kind = offered.kind
        if offered_kind is None:
            if offered.items and expects_array:
                offered_kind = "array"
            elif expects_object:
                offered_kind = "object"
        failures = []
        for wanted in choices:
            kind = offered_kind or wanted.kind
            if wanted.kind and wanted.kind != kind:
                continue
            pair = (wanted.sources, offered.sources)
            if pair in active:
                break

            diff = _Difference()
            if kind in (None, "object"):
                names = set(offered.properties)
                if offered.allowed is not None:
                    names &= offered.allowed
                diff.missing.update(
                    _field_path(prefix, name) for name in wanted.required - names
                )
                for name in sorted(names & wanted.properties.keys()):
                    diff.include(_compare_schemas(
                        _Schema(wanted.properties[name], expected.document),
                        _Schema(offered.properties[name], actual.document),
                        _field_path(prefix, name), active | {pair},
                    ))
            if kind in (None, "array") and wanted.items and offered.items:
                diff.include(_compare_schemas(
                    _Schema(wanted.items, expected.document),
                    _Schema(offered.items, actual.document),
                    prefix + "[]", active | {pair},
                ))
            if not diff.missing and not diff.error:
                break
            failures.append(diff)
        else:
            if not failures:
                kinds = " or ".join(str(choice.kind) for choice in choices)
                result.error = f"Type mismatch: expected '{kinds}', got '{offered.kind}'"
            else:
                # Ignore branches ruled out by a child type mismatch if
                # another branch matches the types but lacks fields.
                applicable = [diff for diff in failures if not diff.error]
                for failure in applicable or failures:
                    result.include(failure)
    return result


@dataclass(frozen=True)
class RuntimeProbeResult:
    """Result of probing a single endpoint."""
    path: str
    method: str
    reachable: bool
    status_code: int = 0
    detail: str = ""


@dataclass
class RuntimeValidationResult:
    """Result of runtime interface validation."""
    compatible: bool = True
    issues: list[CompatIssue] = field(default_factory=list)
    probed_endpoints: int = 0
    reachable: bool = False

    def add(self, issue: CompatIssue) -> None:
        self.issues.append(issue)
        if issue.severity == "error":
            self.compatible = False


async def validate_service_runtime(
    host: str,
    port: int,
    contract_path: str | Path,
    base_dir: str | Path = ".",
    timeout: float = 5.0,
) -> RuntimeValidationResult:
    """Probe a running service to verify it implements the expected API contract.

    For each path/method in the contract's OpenAPI spec:
    1. Send an HTTP request to verify the endpoint exists
    2. Verify the endpoint doesn't return 404 or 405

    Args:
        host: Service host
        port: Service port
        contract_path: Path to the OpenAPI spec file (relative to base_dir)
        base_dir: Base directory for resolving spec paths
        timeout: Timeout per probe request in seconds

    Returns:
        RuntimeValidationResult with compatibility assessment
    """
    result = RuntimeValidationResult()
    base = Path(base_dir)

    # Load the contract spec
    api_paths = _load_api_paths(base, str(contract_path))
    if not api_paths:
        # No paths in contract — nothing to validate
        result.reachable = True
        return result

    # Check reachability first (with retries for startup race)
    reachable = False
    for attempt in range(3):
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port),
                timeout=2.0,
            )
            writer.close()
            await writer.wait_closed()
            reachable = True
            break
        except (asyncio.TimeoutError, ConnectionRefusedError, OSError):
            if attempt < 2:
                await asyncio.sleep(0.5)

    result.reachable = reachable
    if not reachable:
        result.compatible = False
        result.issues.append(CompatIssue(
            consumer="runtime",
            provider="service",
            path="*",
            method="*",
            severity="error",
            detail=f"Service unreachable at {host}:{port}",
        ))
        return result

    # Probe each endpoint
    probes = []
    for path_str, methods in api_paths.items():
        for method in methods:
            probes.append((path_str, method))

    result.probed_endpoints = len(probes)

    # Probe concurrently
    probe_tasks = [
        _probe_endpoint(host, port, path_str, method, timeout)
        for path_str, method in probes
    ]
    probe_results = await asyncio.gather(*probe_tasks, return_exceptions=True)

    for (path_str, method), probe in zip(probes, probe_results):
        if isinstance(probe, Exception):
            result.add(CompatIssue(
                consumer="runtime",
                provider="service",
                path=path_str,
                method=method,
                severity="error",
                detail=f"Probe failed: {probe}",
            ))
            continue
        if not probe.reachable:
            result.add(CompatIssue(
                consumer="runtime",
                provider="service",
                path=path_str,
                method=method,
                severity="error",
                detail=probe.detail or "Endpoint unreachable",
            ))
        elif probe.status_code in (404, 405):
            result.add(CompatIssue(
                consumer="runtime",
                provider="service",
                path=path_str,
                method=method,
                severity="error",
                detail=f"Endpoint returned {probe.status_code} — not implemented",
            ))

    return result


async def _probe_endpoint(
    host: str,
    port: int,
    path: str,
    method: str,
    timeout: float,
) -> RuntimeProbeResult:
    """Send an HTTP request to probe a single endpoint.

    Uses HEAD for safe methods (GET), OPTIONS for others.
    Falls back to the actual method if HEAD/OPTIONS returns 405.
    """
    # Use the actual method for the probe — we just care about 404 vs not-404
    probe_method = method.upper()
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port),
            timeout=timeout,
        )
        request = (
            f"{probe_method} {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Connection: close\r\n"
            f"Content-Length: 0\r\n"
            f"\r\n"
        ).encode("ascii")
        writer.write(request)
        await writer.drain()

        response = await asyncio.wait_for(reader.read(4096), timeout=timeout)
        writer.close()
        await writer.wait_closed()

        status_code = _parse_probe_status(response)
        return RuntimeProbeResult(
            path=path,
            method=probe_method,
            reachable=True,
            status_code=status_code,
        )
    except (asyncio.TimeoutError, ConnectionRefusedError, OSError) as e:
        return RuntimeProbeResult(
            path=path,
            method=probe_method,
            reachable=False,
            detail=str(e),
        )


def _parse_probe_status(response: bytes) -> int:
    """Parse HTTP status code from response bytes."""
    try:
        first_line = response.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        parts = first_line.split(" ")
        if len(parts) >= 2:
            return int(parts[1])
    except (ValueError, IndexError):
        pass
    return 0
