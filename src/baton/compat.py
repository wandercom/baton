"""Static compatibility analysis.

Compares expected dependency interfaces against exposed service APIs.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator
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
            missing = f"Missing required properties: {{{fields}}}"
            detail = f"{missing}. {detail}" if detail else missing
        report.add(CompatIssue(
            consumer=name, provider=provider.name,
            path=path, method=method, severity="error", detail=detail,
        ))
    return report


class _ContractLoader(yaml.SafeLoader):
    """Preserve field spelling while constructing typed schema values."""

    # JSON has no timestamp type. Keep date-like YAML scalars as strings.
    yaml_implicit_resolvers = {
        key: [rule for rule in rules if rule[0] != "tag:yaml.org,2002:timestamp"]
        for key, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        self.flatten_mapping(node)
        result = {}
        for key, value in node.value:
            name = self.construct_scalar(key)
            if (
                name == "required" and isinstance(value, yaml.SequenceNode)
                and all(isinstance(item, yaml.ScalarNode) for item in value.value)
            ):
                result[name] = [self.construct_scalar(item) for item in value.value]
            else:
                result[name] = self.construct_object(value, deep=deep)
        return result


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
    return _Schema([schema], document) if isinstance(schema, (dict, bool)) else None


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


@dataclass(frozen=True)
class _Keys:
    """Names evaluated within the scope of a single closure keyword."""

    names: frozenset[str]
    patterns: tuple[str, ...]

    def matches(self, name: str) -> bool:
        return name in self.names or any(re.search(p, name) for p in self.patterns)


@dataclass
class _Shape:
    """Constraints that apply together at one location in a response."""

    kind: str | None = None
    required: set[str] = field(default_factory=set)
    properties: dict[str, list[Any]] = field(default_factory=dict)
    items: list[Any] = field(default_factory=list)
    patterns: tuple[str, ...] = ()
    evaluates_all: bool = False
    limits: tuple[_Keys, ...] = ()
    accepts_empty: bool = True
    literal: str | None = None
    simple_object: bool = True
    sources: frozenset[int] = frozenset()

    def allows(self, name: str) -> bool:
        return all(limit.matches(name) for limit in self.limits)

    def covers(self, other: _Shape, document: dict) -> bool:
        """Check containment only for fully modeled object constraints."""
        if not self.simple_object or self.kind not in (None, "object"):
            return False
        if other.kind not in (None, "object") or (self.kind and not other.kind):
            return False
        if not self.required <= other.required:
            return False
        if self.limits:
            # A finite bound on the candidate lets us check every possible key.
            bound = next((limit for limit in other.limits if not limit.patterns), None)
            if bound is None or any(
                other.allows(name) and not self.allows(name) for name in bound.names
            ):
                return False
        for name, constraints in self.properties.items():
            if not other.allows(name):
                continue
            offered = {_schema_key(c, document) for c in other.properties.get(name, [])}
            for constraint in constraints:
                if constraint is True or constraint == {}:
                    continue
                if _schema_key(constraint, document) not in offered:
                    return False
        return True

    def possible_object(self) -> bool:
        if any(not self.allows(name) for name in self.required):
            return False
        # If a closure bounds the keys, check whether any nonempty object
        # survives the intersection when oneOf has excluded the empty one.
        if not self.accepts_empty:
            for limit in self.limits:
                if not limit.patterns:
                    return any(self.allows(name) for name in limit.names)
        return True

    def combine(self, other: _Shape) -> _Shape | None:
        kind = self.kind or other.kind
        if self.kind and other.kind and self.kind != other.kind:
            if {self.kind, other.kind} != {"integer", "number"}:
                return None
            kind = "integer"
        if self.literal and other.literal and self.literal != other.literal:
            return None
        properties = self.properties.copy()
        for name, schemas in other.properties.items():
            properties[name] = properties.get(name, []) + schemas
        return _Shape(
            kind=kind,
            required=self.required | other.required,
            properties=properties,
            items=self.items + other.items,
            patterns=self.patterns + other.patterns,
            evaluates_all=self.evaluates_all or other.evaluates_all,
            limits=self.limits + other.limits,
            accepts_empty=self.accepts_empty and other.accepts_empty,
            literal=self.literal or other.literal,
            simple_object=self.simple_object and other.simple_object,
            sources=self.sources | other.sources,
        )


def _intersect(left: list[_Shape], right: list[_Shape]) -> list[_Shape]:
    return [
        combined for a in left for b in right
        if (combined := a.combine(b)) is not None
    ]


def _resolve(document: dict, ref: str) -> Any:
    """Follow a local JSON pointer without loading external documents."""
    if not ref.startswith("#"):
        return None
    ref = unquote(ref)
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


def _normalize_json(value: Any) -> Any:
    """JSON numbers compare by value, while booleans are distinct from numbers."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_normalize_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_json(item) for key, item in value.items()}
    return value


def _schema_key(schema: Any, document: dict) -> str:
    """Compare inline schemas and bare local references in the same document."""
    seen: set[int] = set()
    while isinstance(schema, dict) and schema.keys() == {"$ref"} and id(schema) not in seen:
        seen.add(id(schema))
        target = _resolve(document, schema["$ref"])
        if target is None:
            break
        schema = target
    return json.dumps(_normalize_json(schema), sort_keys=True)


def _literal_shape(value: Any) -> _Shape:
    value = _normalize_json(value)
    kind = {
        type(None): "null", bool: "boolean", int: "integer", float: "number",
        str: "string", list: "array", dict: "object",
    }[type(value)]
    return _Shape(kind=kind, literal=json.dumps(value, sort_keys=True))


def _expand(
    schema: Any, document: dict, active: frozenset[int] = frozenset(),
) -> list[_Shape]:
    """Distribute conjunction over alternatives, deferring child locations."""
    if isinstance(schema, _Shape):
        return [schema]
    if schema is False:
        return []
    if not isinstance(schema, dict) or id(schema) in active:
        return [_Shape(simple_object=schema is True)]
    active = active | {id(schema)}
    target = _resolve(document, schema.get("$ref", ""))
    if "$ref" in schema and str(document.get("openapi", "")).startswith("3.0."):
        return _expand(target, document, active)

    kind = schema.get("type")
    properties = schema.get("properties", {})
    items = schema.get("items")
    shape = _Shape(
        required=set(schema.get("required", [])),
        properties={name: [value] for name, value in properties.items()},
        items=[items] if isinstance(items, (dict, bool)) else [],
        patterns=tuple(schema.get("patternProperties", {})),
        accepts_empty=not schema.get("required") and not schema.get("minProperties"),
        evaluates_all="additionalProperties" in schema,
        simple_object=(
            schema.keys() <= {
                "type", "properties", "required", "additionalProperties",
                "unevaluatedProperties", "allOf", "$ref",
            }
            and isinstance(schema.get("additionalProperties", True), bool)
            and isinstance(schema.get("unevaluatedProperties", True), bool)
            and ("$ref" not in schema or isinstance(target, (dict, bool)))
        ),
        sources=frozenset({id(schema)}) if schema.keys() - {"$ref"} else frozenset(),
    )
    # additionalProperties only sees declarations in this exact subschema.
    if schema.get("additionalProperties") is False:
        shape.limits = (_Keys(frozenset(properties), shape.patterns),)
    if schema.get("maxProperties") == 0:
        shape.limits += (_Keys(frozenset(), ()),)
    shapes = [shape]
    if kind:
        kinds = kind if isinstance(kind, list) else [kind]
        shapes = _intersect(shapes, [_Shape(kind=k) for k in kinds])

    for values in ([schema["const"]] if "const" in schema else None, schema.get("enum")):
        if values is not None:
            shapes = _intersect(shapes, [_literal_shape(value) for value in values])
    if isinstance(target, (dict, bool)):
        shapes = _intersect(shapes, _expand(target, document, active))
    for member in schema.get("allOf", []):
        shapes = _intersect(shapes, _expand(member, document, active))
    if "oneOf" in schema:
        branches = [_expand(member, document, active) for member in schema["oneOf"]]
        # An empty object is valid only if exactly one branch accepts it.
        empty_matches = sum(
            any(option.kind in (None, "object") and option.accepts_empty for option in branch)
            for branch in branches
        )
        choices = []
        keys = [_schema_key(m, document) for m in schema["oneOf"]]
        counts = Counter(keys)
        for index, (key, branch) in enumerate(zip(keys, branches)):
            if counts[key] > 1:
                continue
            for option in branch:
                # A value matching another member too cannot select this one.
                if any(
                    sibling.covers(option, document)
                    for i, siblings in enumerate(branches) if i != index
                    for sibling in siblings
                ):
                    continue
                option.accepts_empty &= empty_matches == 1
                choices.append(option)
        shapes = _intersect(shapes, choices)

    # unevaluatedProperties also sees declarations in the selected branches.
    if "unevaluatedProperties" in schema:
        for option in shapes:
            if schema["unevaluatedProperties"] is False and not option.evaluates_all:
                option.limits += (_Keys(frozenset(option.properties), option.patterns),)
            option.evaluates_all = True
    return shapes


@dataclass
class _Schema:
    parts: list[Any]
    document: dict

    def alternatives(self) -> list[_Shape]:
        shapes = [_Shape()]
        for part in self.parts:
            shapes = _intersect(shapes, _expand(part, self.document))
        return [s for s in shapes if s.kind != "object" or s.possible_object()]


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


def _property_variants(
    offered: _Shape, choices: list[_Shape], document: dict,
) -> Iterator[_Shape]:
    """Let each provider property alternative select its own client branch."""
    if offered.kind == "object" and len(choices) > 1:
        for name, parts in offered.properties.items():
            if not offered.allows(name) or not any(name in c.properties for c in choices):
                continue
            options = _Schema(parts, document).alternatives()
            if len(options) < 2:
                continue
            for option in options:
                properties = offered.properties.copy()
                properties[name] = [option]
                yield from _property_variants(
                    replace(offered, properties=properties), choices, document,
                )
            return
    yield offered


def _compare_schemas(
    expected: _Schema,
    actual: _Schema,
    prefix: str = "",
    active: frozenset[_Pair] = frozenset(),
) -> _Difference:
    """Every provider shape must satisfy at least one consumer alternative."""
    result = _Difference()
    choices = expected.alternatives()
    for offered in actual.alternatives():
        kinds = [offered.kind]
        if offered.kind is None:
            kinds = []
            if any(c.kind == "object" or (not c.kind and (c.required or c.properties))
                   for c in choices):
                kinds.append("object")
            if offered.items and any(c.kind == "array" or (not c.kind and c.items)
                                     for c in choices):
                kinds.append("array")
        for kind in kinds or [None]:
            if kind == "object" and not offered.possible_object():
                continue
            variants = _property_variants(replace(offered, kind=kind), choices, actual.document)
            for variant in variants:
                result.include(_match_shape(
                    choices, variant, expected.document, actual.document, prefix, active,
                ))
    return result


def _match_shape(
    choices: list[_Shape], offered: _Shape, expected_doc: dict, actual_doc: dict,
    prefix: str, active: frozenset[_Pair],
) -> _Difference:
    result = _Difference()
    failures = []
    for wanted in choices:
        kind = offered.kind or wanted.kind
        if wanted.kind and wanted.kind != kind and (wanted.kind, kind) != ("number", "integer"):
            continue
        if wanted.literal and offered.literal and wanted.literal != offered.literal:
            continue
        pair = (wanted.sources, offered.sources)
        if pair in active:
            break

        diff = _Difference()
        if kind in (None, "object"):
            names = {name for name in offered.properties if offered.allows(name)}
            diff.missing.update(
                _field_path(prefix, name) for name in wanted.required - names
            )
            for name in sorted(names & wanted.properties.keys()):
                if not wanted.allows(name):
                    continue
                diff.include(_compare_schemas(
                    _Schema(wanted.properties[name], expected_doc),
                    _Schema(offered.properties[name], actual_doc),
                    _field_path(prefix, name), active | {pair},
                ))
        if kind in (None, "array") and wanted.items and offered.items:
            diff.include(_compare_schemas(
                _Schema(wanted.items, expected_doc),
                _Schema(offered.items, actual_doc),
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
