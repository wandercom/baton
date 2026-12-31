"""Static compatibility analysis.

Compares expected dependency interfaces against exposed service APIs.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from itertools import product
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

    failures: dict[tuple[str, str, str], _Failure] = {}
    for consumer in consumers:
        for dep in consumer.dependencies:
            if dep.name != provider.name:
                continue
            if not dep.expected_api:
                continue

            expected_paths = _load_api_paths(base, dep.expected_api)
            _compare_paths(
                consumer.name, provider.name,
                expected_paths, provider_paths, failures,
            )

    for (name, path, method), failure in failures.items():
        detail = failure.mismatch
        if failure.missing:
            names = ", ".join(repr(name) for name in sorted(failure.missing))
            detail = f"Missing required properties: {{{names}}}"
        report.add(CompatIssue(
            consumer=name, provider=provider.name,
            path=path, method=method, severity="error", detail=detail,
        ))
    return report


class _ContractLoader(yaml.SafeLoader):
    """Keep the original spelling of schema names before YAML coerces scalars."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        for key, value in node.value:
            if key.value in ("properties", "schemas", "$defs") and isinstance(
                value, yaml.MappingNode
            ):
                self.flatten_mapping(value)
                names = [name for name, _ in value.value]
            elif key.value in ("required", "type") and isinstance(
                value, yaml.SequenceNode
            ):
                names = value.value
            elif key.value == "type" and value.value == "null":
                names = [value]
            else:
                continue
            for name in names:
                if isinstance(name, yaml.ScalarNode):
                    name.tag = "tag:yaml.org,2002:str"
        return super().construct_mapping(node, deep)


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


def _extract_response_schema(operation: dict, spec: dict) -> Any:
    """Extract the success response schema from an operation."""
    responses = operation.get("responses", {})
    success = responses.get("200") or responses.get("201") or {}
    content = success.get("content", {}).get("application/json", {})
    schema = content.get("schema")
    if isinstance(schema, dict) and schema.keys() == {"$ref"}:
        ref = schema["$ref"]
        if isinstance(ref, str) and _resolve(spec, ref) is None:
            return None
    return _Schema(spec, (schema,)) if schema is not None else None


def _compare_paths(
    consumer: str,
    provider: str,
    expected: dict[str, dict[str, Any]],
    actual: dict[str, dict[str, Any]],
    failures: dict[tuple[str, str, str], _Failure],
) -> None:
    """Compare expected paths/methods against actual."""
    for path, methods in expected.items():
        for method, expected_schema in methods.items():
            if path not in actual:
                failure = _Failure(mismatch=(
                    f"Path '{path}' expected by {consumer} but not provided by {provider}"
                ))
            elif method not in actual[path]:
                failure = _Failure(mismatch=(
                    f"{method} {path} expected by {consumer} but not provided by {provider}"
                ))
            else:
                actual_schema = actual[path][method]
                if expected_schema is None or actual_schema is None:
                    continue
                failure = _compare_schemas(expected_schema, actual_schema)
            if failure:
                key = (consumer, path, method)
                failures.setdefault(key, _Failure()).update(failure)


@dataclass
class _Failure:
    missing: set[str] = field(default_factory=set)
    mismatch: str = ""

    def __bool__(self) -> bool:
        return bool(self.missing or self.mismatch)

    def update(self, other: _Failure) -> None:
        self.missing.update(other.missing)
        self.mismatch = self.mismatch or other.mismatch


@dataclass
class _Branch:
    """Conjunctive constraints at one location in one choice of alternatives."""

    parts: tuple[dict, ...] = ()
    # Each rule constrains names outside its own evaluated property set.
    restrictions: tuple[tuple[set[str], Any], ...] = ()

    def combine(self, other: _Branch) -> _Branch:
        return _Branch(self.parts + other.parts, self.restrictions + other.restrictions)

    def properties(self) -> set[str]:
        return {name for part in self.parts for name in part.get("properties") or {}}

    def types(self) -> set[str] | None:
        allowed: set[str] | None = None
        for part in self.parts:
            kind = part.get("type")
            if not kind:
                continue
            kinds = set(kind) if isinstance(kind, list) else {kind}
            if part.get("nullable") is True:
                kinds.add("null")
            if allowed is not None:
                if "integer" in kinds and "number" in allowed:
                    allowed.add("integer")
                if "integer" in allowed and "number" in kinds:
                    kinds.add("integer")
                kinds &= allowed
            allowed = kinds
        return allowed


def _resolve(document: dict, ref: str) -> Any:
    """Resolve a local JSON pointer without fetching external documents."""
    if not ref.startswith("#/"):
        return None
    target: Any = document
    for token in unquote(ref[2:]).split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict):
            target = target.get(key)
        elif isinstance(target, list) and key.isdecimal():
            if len(key) > len(str(len(target))):
                return None
            index = int(key)
            target = target[index] if index < len(target) else None
        else:
            return None
    return target


def _expand(document: dict, node: Any, seen: frozenset[int]) -> list[_Branch]:
    """Distribute allOf and reference siblings over independent oneOf choices."""
    if node is False:
        return []
    if not isinstance(node, dict) or id(node) in seen:
        return [_Branch()]
    seen = seen | {id(node)}
    base = _Branch((node,))
    if "additionalProperties" in node:
        base.restrictions = ((base.properties(), node["additionalProperties"]),)
    branches = [base]
    members = list(node.get("allOf") or [])
    if isinstance(node.get("$ref"), str):
        members.append(_resolve(document, node["$ref"]))
    for member in members:
        choices = _expand(document, member, seen)
        branches = [a.combine(b) for a, b in product(branches, choices)]
    if node.get("oneOf"):
        choices = [
            branch for option in node["oneOf"]
            for branch in _expand(document, option, seen)
        ]
        branches = [a.combine(b) for a, b in product(branches, choices)]

    # Unlike additionalProperties, unevaluatedProperties sees fields evaluated
    # by successful subschemas, but not fields from an enclosing sibling.
    if "unevaluatedProperties" in node:
        for branch in branches:
            if not branch.restrictions:
                rule = (branch.properties(), node["unevaluatedProperties"])
                branch.restrictions = (rule,)
    return branches


@dataclass
class _Schema:
    document: dict
    nodes: tuple[Any, ...]

    def identity(self) -> frozenset[int]:
        # A bare reference and its target describe the same recursion step.
        identities = set()
        for node in self.nodes:
            visited = set()
            while isinstance(node, dict) and node.keys() == {"$ref"}:
                ref = node["$ref"]
                if not isinstance(ref, str) or ref in visited:
                    break
                visited.add(ref)
                node = _resolve(self.document, ref)
            identities.add(id(node))
        return frozenset(identities)

    def branches(self) -> list[_Branch]:
        groups = [_expand(self.document, node, frozenset()) for node in self.nodes]
        result = []
        for parts in product(*groups):
            branch = _Branch()
            for part in parts:
                branch = branch.combine(part)
            if branch.types() != set():
                result.append(branch)
        return result


@dataclass
class _Shape:
    kind: str | None
    required: set[str]
    properties: dict[str, _Schema]
    items: _Schema | None


def _shapes(schema: _Schema) -> list[_Shape]:
    shapes = []
    blocked = []
    for branch in schema.branches():
        required = {
            name if isinstance(name, str) else json.dumps(name)
            for p in branch.parts for name in p.get("required") or []
        }
        names = branch.properties()
        properties = {}
        possible = True
        prohibited = any(
            rule is False and required - evaluated
            for evaluated, rule in branch.restrictions
        )
        for name in names:
            rules = [
                rule for evaluated, rule in branch.restrictions if name not in evaluated
            ]
            if any(rule is False for rule in rules):
                continue
            nodes = tuple(
                p["properties"][name] for p in branch.parts
                if name in (p.get("properties") or {})
            ) + tuple(rule for rule in rules if isinstance(rule, dict))
            child = _Schema(schema.document, nodes)
            # Conflicting constraints on a required value rule out the
            # entire object. An optional conflicting value can be omitted.
            if not child.branches():
                if name in required:
                    possible = False
                continue
            properties[name] = child
        nodes = tuple(p["items"] for p in branch.parts if "items" in p)
        items = _Schema(schema.document, nodes) if nodes else None
        kinds = branch.types()
        for kind in sorted(kinds) if kinds else [None]:
            if kind in (None, "object") and not possible:
                continue
            shape = _Shape(kind, required, properties, items)
            if kind in (None, "object") and prohibited:
                blocked.append(shape)
            else:
                shapes.append(shape)
    # A contradictory alternative cannot supply a response. If the only
    # declaration is closed, still diagnose fields excluded by that closure.
    return shapes or blocked


def _field_path(prefix: str, name: str) -> str:
    if not name or any(char in name for char in ".[]"):
        return f"{prefix}[{json.dumps(name, ensure_ascii=False)}]"
    return f"{prefix}.{name}" if prefix else name


def _compare_schemas(
    expected: _Schema,
    actual: _Schema,
    prefix: str = "",
    seen: frozenset = frozenset(),
) -> _Failure:
    """Each provider choice must satisfy a complete consumer alternative."""
    pair = (expected.identity(), actual.identity())
    failure = _Failure()
    if pair in seen:
        return failure
    seen = seen | {pair}
    choices = _shapes(expected)
    kinds = {k for k in ("object", "array") if any(c.kind == k for c in choices)}
    for choice in choices:
        if choice.kind is None:
            if choice.required or choice.properties:
                kinds.add("object")
            if choice.items:
                kinds.add("array")
    for offered in _shapes(actual):
        # An untyped provider still needs to cover object/array requirements.
        # A null alternative cannot satisfy the object part of a union.
        if offered.kind is None and kinds:
            for kind in sorted(kinds):
                failure.update(_match_shape(choices, offered, kind, prefix, seen))
        else:
            failure.update(_match_shape(choices, offered, offered.kind, prefix, seen))
    return failure


def _match_shape(
    choices: list[_Shape],
    offered: _Shape,
    kind: str | None,
    prefix: str,
    seen: frozenset,
) -> _Failure:
    attempts = []
    for wanted in choices:
        if wanted.kind and kind and wanted.kind != kind:
            continue
        attempt = _Failure()
        if kind in (None, "object"):
            for name in wanted.required - offered.properties.keys():
                attempt.missing.add(_field_path(prefix, name))
            common = wanted.properties.keys() & offered.properties.keys()
            for name in sorted(common):
                attempt.update(_compare_schemas(
                    wanted.properties[name], offered.properties[name],
                    _field_path(prefix, name), seen,
                ))
        if kind in (None, "array") and wanted.items and offered.items:
            attempt.update(_compare_schemas(
                wanted.items, offered.items, prefix + "[]", seen,
            ))
        if not attempt:
            return attempt
        attempts.append(attempt)

    if not attempts:
        if not choices:
            return _Failure()
        return _Failure(mismatch=(
            f"Type mismatch: expected '{choices[0].kind}', got '{kind}'"
        ))

    # Prefer applicable alternatives over ones with incompatible child types.
    applicable = [a for a in attempts if not a.mismatch] or attempts
    shared = set.intersection(*(a.missing for a in applicable))
    if shared:
        return _Failure(missing=shared)
    failure = _Failure()
    for attempt in applicable:
        failure.update(attempt)
    return failure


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
