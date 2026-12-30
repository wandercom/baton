"""Static compatibility analysis.

Compares expected dependency interfaces against exposed service APIs.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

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
                expected_paths, provider_paths, report,
            )

    return report


class _OpenAPILoader(yaml.SafeLoader):
    """Keep YAML 1.1 boolean aliases such as on and off as field names."""

    def resolve(self, kind, value, implicit):
        tag = super().resolve(kind, value, implicit)
        if tag == "tag:yaml.org,2002:bool" and value.lower() not in ("true", "false"):
            return "tag:yaml.org,2002:str"
        return tag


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
            spec = yaml.load(f, Loader=_OpenAPILoader)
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


def _local_target(spec: dict, ref: str) -> Any:
    """Follow a JSON Pointer within this document only."""
    if not ref.startswith("#/"):
        return {}
    target: Any = spec
    for token in unquote(ref[2:]).split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and key in target:
            target = target[key]
        elif isinstance(target, list) and key.isdecimal() and int(key) < len(target):
            target = target[int(key)]
        else:
            return {}
    return target


def _schema_types(value: str | list[str]) -> set[str]:
    types = {value} if isinstance(value, str) else set(value)
    if "number" in types:
        types.add("integer")
    return types


def _extract_response_schema(operation: dict, spec: dict) -> Any:
    """Extract the success response schema from an operation."""
    responses = operation.get("responses", {})
    success = responses.get("200") or responses.get("201") or {}
    content = success.get("content", {}).get("application/json", {})
    legacy = str(spec.get("openapi", "")).startswith("3.0")
    resolved: dict[tuple[frozenset[int], frozenset[int]], dict] = {}

    def resolve(parts: list, expanded: frozenset[int] = frozenset()) -> dict | bool:
        # Collect the constraints at one location before descending into children.
        constraints = {}
        visited = set()
        while parts:
            part = parts.pop()
            if part is False:
                return False
            if not isinstance(part, dict) or id(part) in visited:
                continue
            visited.add(id(part))
            if "$ref" in part:
                parts.append(_local_target(spec, part["$ref"]))
                if legacy:
                    continue
            parts.extend(part.get("allOf", []))
            constraints[id(part)] = part

        key = (frozenset(constraints), expanded)
        if key in resolved:
            return resolved[key]
        result: dict = {}
        resolved[key] = result
        properties: dict[str, list] = {}
        closed = []
        required = set()
        items = []
        for part in constraints.values():
            if "type" in part:
                if "type" in result:
                    common = _schema_types(result["type"]) & _schema_types(part["type"])
                    result["type"] = sorted(common)
                else:
                    result["type"] = part["type"]
            if part.get("additionalProperties") is False:
                result["additionalProperties"] = False
                closed.append(part)
            required.update(part.get("required", []))
            for name, child in part.get("properties", {}).items():
                properties.setdefault(name, []).append(child)
            if "items" in part:
                items.append(part["items"])
        if required:
            result["required"] = sorted(required)
        if properties:
            result["properties"] = {
                name: resolve(children)
                for name, children in properties.items()
                # Each closed schema only admits its own properties and patterns.
                if all(
                    name in part.get("properties", {})
                    or any(re.search(pattern, name) for pattern in part.get("patternProperties", {}))
                    for part in closed
                )
            }
        if items:
            result["items"] = resolve(items)
        # Each alternative also has to satisfy the constraints at this location.
        for identity, part in constraints.items():
            if identity not in expanded and part.get("oneOf"):
                result["oneOf"] = [
                    resolve([*constraints.values(), branch], expanded | {identity})
                    for branch in part["oneOf"]
                ]
                break
        return result

    return resolve([content.get("schema", {})]) or None


def _compare_paths(
    consumer: str,
    provider: str,
    expected: dict[str, dict[str, Any]],
    actual: dict[str, dict[str, Any]],
    report: CompatReport,
) -> None:
    """Compare expected paths/methods against actual."""
    for path, methods in expected.items():
        if path not in actual:
            for method in methods:
                report.add(CompatIssue(
                    consumer=consumer, provider=provider,
                    path=path, method=method, severity="error",
                    detail=f"Path '{path}' expected by {consumer} but not provided by {provider}",
                ))
            continue
        for method, expected_schema in methods.items():
            if method not in actual[path]:
                report.add(CompatIssue(
                    consumer=consumer, provider=provider,
                    path=path, method=method, severity="error",
                    detail=f"{method} {path} expected by {consumer} but not provided by {provider}",
                ))
                continue
            actual_schema = actual[path][method]
            if expected_schema and actual_schema:
                _compare_schemas(
                    consumer, provider, path, method,
                    expected_schema, actual_schema, report,
                )


def _field_path(location: str, name: str) -> str:
    if not name or any(char in name for char in ".[]"):
        return f"{location}[{json.dumps(name, ensure_ascii=False)}]"
    return f"{location}.{name}" if location else name


def _compare_schemas(
    consumer: str,
    provider: str,
    path: str,
    method: str,
    expected: dict,
    actual: dict,
    report: CompatReport,
) -> None:
    """Structural subtype check: expected fields must exist in actual.

    Provider can return extra fields (structural subtyping).
    """
    # Only cut cycles on the current branch. Siblings may reuse a component.
    ancestors: frozenset[tuple[int, int]] = frozenset()
    unconstrained: dict = {}
    pending = [(expected, actual, "", ancestors)]
    missing: set[str] = set()
    while pending:
        expected, actual, location, ancestors = pending.pop()
        pair = (id(expected), id(actual))
        if pair in ancestors:
            continue
        ancestors = ancestors | {pair}

        if "oneOf" in actual:
            for branch in actual["oneOf"]:
                if branch is not False:
                    pending.append((expected, branch, location, ancestors))
            continue

        expected_type = expected.get("type")
        actual_type = actual.get("type")
        if (
            expected_type and actual_type
            and not _schema_types(actual_type) <= _schema_types(expected_type)
        ):
            report.add(CompatIssue(
                consumer=consumer, provider=provider,
                path=path, method=method, severity="error",
                detail=f"Type mismatch: expected '{expected_type}', got '{actual_type}'",
            ))
            continue

        # Object and array keywords only apply to values of the matching type.
        types = _schema_types(actual_type) if actual_type is not None else None
        if types is None or "object" in types:
            actual_props = actual.get("properties", {})
            for name in expected.get("required", []):
                if name not in actual_props or actual_props[name] is False:
                    missing.add(_field_path(location, name))
            for name, child in expected.get("properties", {}).items():
                provided = actual_props.get(name)
                if isinstance(child, dict) and isinstance(provided, dict):
                    pending.append((child, provided, _field_path(location, name), ancestors))

        if types is not None and "array" not in types:
            continue
        # False forbids items. True, {} and absent items impose no constraints.
        exp_items = expected.get("items")
        act_items = actual.get("items", unconstrained)
        if exp_items is False and act_items is not False:
            report.add(CompatIssue(
                consumer=consumer, provider=provider,
                path=path, method=method, severity="error",
                detail=f"Unexpected array items at {location}[]",
            ))
        elif isinstance(exp_items, dict) and exp_items and act_items is not False:
            pending.append((exp_items, act_items, location + "[]", ancestors))

    if missing:
        fields = ", ".join(repr(name) for name in sorted(missing))
        report.add(CompatIssue(
            consumer=consumer, provider=provider,
            path=path, method=method, severity="error",
            detail=f"Missing required properties: {{{fields}}}",
        ))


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
