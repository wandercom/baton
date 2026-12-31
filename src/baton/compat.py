"""Static compatibility analysis.

Compares expected dependency interfaces against exposed service APIs.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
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
            missing = f"Missing required properties: {{{names}}}"
            detail = f"{detail}\n{missing}" if detail else missing
        report.add(CompatIssue(
            consumer=name, provider=provider.name,
            path=path, method=method, severity="error", detail=detail,
        ))
    return report


class _ContractLoader(yaml.SafeLoader):
    """Keep the original spelling of schema names before YAML coerces scalars."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        mappings = ("properties", "patternProperties", "schemas", "$defs")
        for key, value in node.value:
            if key.value in mappings and isinstance(value, yaml.MappingNode):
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

    document = _Document(spec)
    result: dict[str, dict[str, Any]] = {}
    for path_str, methods in spec.get("paths", {}).items():
        result[path_str] = {}
        for method, operation in methods.items():
            if method.startswith("x-") or method == "parameters":
                continue
            result[path_str][method.upper()] = _extract_response_schema(
                operation, document
            )
    return result


def _extract_response_schema(operation: dict, document: _Document) -> _Schema | None:
    """Extract the success response schema from an operation."""
    responses = operation.get("responses", {})
    success = responses.get("200") or responses.get("201") or {}
    content = success.get("content", {}).get("application/json", {})
    schema = content.get("schema")
    if schema is None:
        return None
    if document.reference_only(schema) and document.resolve(schema) is None:
        return None
    return _Schema(document, (schema,))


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


def _literal(value: Any) -> tuple[str, Any]:
    """JSON equality distinguishes booleans from numbers, including 0 and 1."""
    if value is None:
        return "null", None
    if isinstance(value, bool):
        return "boolean", value
    if isinstance(value, (int, float)):
        kind = "integer" if isinstance(value, int) or value.is_integer() else "number"
        return kind, value
    if isinstance(value, list):
        return "array", tuple(map(_literal, value))
    if isinstance(value, dict):
        return "object", frozenset((k, _literal(v)) for k, v in value.items())
    return "string", value


def _patterns(part: dict, name: str) -> list[Any]:
    return [
        rule for pattern, rule in (part.get("patternProperties") or {}).items()
        if re.search(pattern, name)
    ]


@dataclass
class _Branch:
    """Conjunctive constraints at one location in one choice of alternatives."""

    parts: tuple[dict, ...] = ()
    # Each rule constrains names outside its own evaluated property set.
    restrictions: tuple[tuple[tuple[dict, ...], Any], ...] = ()
    excluded: tuple[_Branch, ...] = ()

    def combine(self, other: _Branch) -> _Branch:
        return _Branch(
            self.parts + other.parts,
            self.restrictions + other.restrictions,
            self.excluded + other.excluded,
        )

    def required(self) -> set[str]:
        return {
            name if isinstance(name, str) else json.dumps(name)
            for part in self.parts for name in part.get("required") or []
        }

    def properties(self) -> set[str]:
        return {name for part in self.parts for name in part.get("properties") or {}}

    def limits(self, unit: str) -> tuple[int, int | None]:
        """Intersect valid JSON Schema count bounds from all conjuncts."""
        minimum = 0
        maximum = None
        for part in self.parts:
            for key in ("min", "max"):
                count = part.get(key + unit)
                if isinstance(count, float) and count.is_integer():
                    count = int(count)
                if type(count) is not int or count < 0:
                    continue
                if key == "min":
                    minimum = max(minimum, count)
                elif maximum is None or count < maximum:
                    maximum = count
        return minimum, maximum

    def finite_names(
        self, document: _Document, memo: dict[frozenset[int], bool],
    ) -> set[str] | None:
        """Find a finite upper bound on names, if any one scope imposes one."""
        for scope, rule in self.restrictions:
            if _Schema(document, (rule,)).can_occur(memo):
                continue
            names = {name for p in scope for name in p.get("properties") or {}}
            patterns = (
                (pattern, child) for p in scope
                for pattern, child in (p.get("patternProperties") or {}).items()
            )
            for pattern, child in patterns:
                if not _Schema(document, (child,)).can_occur(memo):
                    continue
                # A literal anchored at both ends adds just one candidate.
                # Otherwise leave the number of matching names unbounded.
                literal = re.fullmatch(r"\^([\w -]*)\$", pattern)
                if not literal:
                    break
                names.add(literal[1])
            else:
                return names
        return None

    def rules(self, name: str) -> tuple[Any, ...]:
        rules = []
        for part in self.parts:
            properties = part.get("properties") or {}
            if name in properties:
                rules.append(properties[name])
            rules.extend(_patterns(part, name))
        for scope, rule in self.restrictions:
            if not any(
                name in (p.get("properties") or {}) or _patterns(p, name)
                for p in scope
            ):
                rules.append(rule)
        return tuple(rules)

    def values(self) -> dict[tuple, Any] | None:
        """Intersect finite value constraints, retaining their original JSON values."""
        result = None
        for part in self.parts:
            for key in ("const", "enum"):
                if key not in part:
                    continue
                values = [part[key]] if key == "const" else part[key]
                options = {_literal(v): v for v in values}
                if result is None:
                    result = options
                else:
                    result = {k: v for k, v in result.items() if k in options}
        if result is not None:
            kinds = self.types()
            if kinds is not None:
                if "number" in kinds:
                    kinds.add("integer")
                result = {k: v for k, v in result.items() if k[0] in kinds}
        return result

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


class _Document:
    """Local references are relative to the enclosing schema resource."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.legacy = str(spec.get("openapi", "")).startswith("3.0.")
        self.resources: dict[int, dict] = {}
        self.anchors: dict[tuple[int, str], dict] = {}
        if not self.legacy:
            self._index(spec, spec, set())

    def _index(self, node: Any, root: dict, seen: set[int]) -> None:
        if not isinstance(node, (dict, list)) or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, list):
            for child in node:
                self._index(child, root, seen)
            return
        if isinstance(node.get("$id"), str):
            root = node
        if "$ref" in node:
            self.resources[id(node)] = root
        anchor = node.get("$anchor")
        if isinstance(anchor, str):
            self.anchors[id(root), anchor] = node
        for child in node.values():
            self._index(child, root, seen)

    def reference_only(self, node: Any) -> bool:
        return (
            isinstance(node, dict) and isinstance(node.get("$ref"), str)
            and (self.legacy or node.keys() == {"$ref"})
        )

    def resolve(self, node: dict) -> Any:
        ref = node["$ref"]
        if not ref.startswith("#"):
            return None
        root = self.resources.get(id(node), self.spec)
        fragment = unquote(ref[1:])
        if not fragment:
            return root
        if not fragment.startswith("/"):
            return self.anchors.get((id(root), fragment))
        return _pointer(root, fragment)


def _pointer(target: Any, fragment: str) -> Any:
    for token in fragment[1:].split("/"):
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


def _expand(document: _Document, node: Any, seen: frozenset[int]) -> list[_Branch]:
    """Distribute allOf and reference siblings over independent oneOf choices."""
    if node is False:
        return []
    if not isinstance(node, dict) or id(node) in seen:
        return [_Branch()]
    seen = seen | {id(node)}
    if document.reference_only(node):
        return _expand(document, document.resolve(node), seen)
    base = _Branch((node,))
    if "additionalProperties" in node:
        base.restrictions = ((base.parts, node["additionalProperties"]),)
    branches = [base]
    members = list(node.get("allOf") or [])
    if isinstance(node.get("$ref"), str):
        members.append(document.resolve(node))
    for member in members:
        choices = _expand(document, member, seen)
        branches = [a.combine(b) for a, b in product(branches, choices)]
    if node.get("oneOf"):
        options = [_expand(document, option, seen) for option in node["oneOf"]]
        choices = []
        for i, option in enumerate(options):
            others = tuple(b for j, group in enumerate(options) if j != i for b in group)
            choices.extend(b.combine(_Branch(excluded=others)) for b in option)
        branches = [a.combine(b) for a, b in product(branches, choices)]

    # Unlike additionalProperties, unevaluatedProperties sees fields evaluated
    # by successful subschemas, but not fields from an enclosing sibling.
    if "unevaluatedProperties" in node:
        for branch in branches:
            if not branch.restrictions:
                rule = (branch.parts, node["unevaluatedProperties"])
                branch.restrictions = (rule,)
    return branches


@dataclass
class _Schema:
    document: _Document
    nodes: tuple[Any, ...]

    def identity(self) -> frozenset[int]:
        # A bare reference and its target describe the same recursion step.
        identities = set()
        for node in self.nodes:
            visited = set()
            while self.document.reference_only(node) and id(node) not in visited:
                visited.add(id(node))
                node = self.document.resolve(node)
            identities.add(id(node))
        return frozenset(identities)

    def can_occur(self, memo: dict[frozenset[int], bool]) -> bool:
        """Check descendants without treating a recursive edge as a contradiction."""
        key = self.identity()
        if key not in memo:
            memo[key] = True
            memo[key] = bool(_shapes(self, memo=memo))
        return memo[key]

    def finite_values(self) -> dict[tuple, Any] | None:
        values = {}
        for branch in self.branches():
            options = branch.values()
            if options is None:
                return None
            values.update(options)
        return values

    def branches(self) -> list[_Branch]:
        groups = [_expand(self.document, node, frozenset()) for node in self.nodes]
        result = []
        for parts in product(*groups):
            branch = _Branch()
            for part in parts:
                branch = branch.combine(part)
            if branch.types() != set() and branch.values() != {}:
                result.append(branch)
        return result


def _covers_object(
    other: _Branch,
    required: set[str],
    allowed: set[str] | None,
    properties: dict[str, _Schema],
) -> bool:
    """Can we prove that every such object also matches another oneOf option?"""
    kinds = other.types()
    if kinds is not None and "object" not in kinds:
        return False
    if other.excluded or not other.required() <= required:
        return False
    values = other.values()
    if values is not None and (allowed != set() or _literal({}) not in values):
        return False
    minimum, maximum = other.limits("Properties")
    if len(required) < minimum:
        return False
    if maximum is not None and (allowed is None or len(allowed) > maximum):
        return False
    if allowed is None:
        if other.restrictions or any(p.get("patternProperties") for p in other.parts):
            return False
        allowed = other.properties()
    for name in allowed:
        for rule in other.rules(name):
            if rule is False:
                return False
            if not rule or rule is True:
                continue
            child = properties.get(name)
            if child is None:
                return False
            if any(_literal(rule) == _literal(node) for node in child.nodes):
                continue
            if not rule.keys() <= {"const", "enum", "type"}:
                return False
            values = child.finite_values()
            constraint = _Branch((rule,))
            options = constraint.values()
            if values is None or options is None or not values.keys() <= options.keys():
                return False
    return True


def _exclusive_object(
    branch: _Branch, required: set[str], properties: dict[str, _Schema],
    allowed: set[str] | None,
) -> bool:
    """Remove overlaps, including an option that covers just the empty object."""
    for other in branch.excluded:
        if _covers_object(other, required, allowed, properties):
            return False
        # If omitting a field forces a second match, that field is mandatory
        # in every exclusive instance. The converse makes it unavailable.
        candidates = set(properties) if allowed is None else allowed
        for name in sorted(candidates - required):
            if allowed is not None and _covers_object(
                other, required, allowed - {name}, properties,
            ):
                required.add(name)
            elif _covers_object(other, required | {name}, allowed, properties):
                properties.pop(name, None)
                if allowed is not None:
                    allowed.remove(name)
    return True


@dataclass
class _Shape:
    kind: str | None
    required: set[str]
    properties: dict[str, _Schema]
    items: _Schema | None
    value: tuple | None
    branch: _Branch
    allowed: set[str] | None

    def offers(self, choices: list[_Shape]) -> Iterator[_Shape]:
        """Different values of a discriminator may select different client branches."""
        if len(choices) < 2 or self.kind not in (None, "object"):
            yield self
            return
        variants = {}
        for name, child in self.properties.items():
            values = child.finite_values()
            if not values or len(values) < 2:
                continue
            if any(
                name in c.properties and c.properties[name].finite_values() is not None
                for c in choices
            ):
                variants[name] = [
                    _Schema(child.document, child.nodes + ({"const": value},))
                    for value in values.values()
                ]
        if not variants:
            yield self
            return
        for combo in product(*variants.values()):
            yield replace(self, properties=self.properties | dict(zip(variants, combo)))

    def overlaps(self, wanted: _Shape) -> bool:
        return any(
            _covers_object(other, self.required, self.allowed, self.properties)
            for other in wanted.branch.excluded
        )


def _shapes(
    schema: _Schema,
    *,
    provider: bool = False,
    memo: dict[frozenset[int], bool] | None = None,
) -> list[_Shape]:
    checking_child = memo is not None
    if memo is None:
        memo = {}
    shapes = []
    blocked = []
    for branch in schema.branches():
        required = branch.required()
        properties = {}
        possible = True
        names = branch.properties()
        minimum, maximum = branch.limits("Properties")
        allowed = set() if maximum == 0 else branch.finite_names(schema.document, memo)
        for name in names | required | (allowed or set()):
            nodes = branch.rules(name)
            child = _Schema(schema.document, nodes)
            # Conflicting constraints on a required value rule out the
            # entire object. An optional conflicting value can be omitted.
            if not child.can_occur(memo):
                if allowed is not None:
                    allowed.discard(name)
                if name in required:
                    possible = False
                continue
            if name in names:
                properties[name] = child
        if maximum == 0:
            properties.clear()
        if branch.excluded and possible:
            possible = _exclusive_object(branch, required, properties, allowed)
        # Exclusivity can remove names or make optional names mandatory.
        # Only a closed object has a finite set of available property names.
        if maximum is not None and max(minimum, len(required)) > maximum:
            possible = False
        if allowed is not None and minimum > len(allowed):
            possible = False
        nodes = tuple(p["items"] for p in branch.parts if "items" in p)
        items = _Schema(schema.document, nodes) if nodes or provider else None
        min_items, max_items = branch.limits("Items")
        array_possible = max_items is None or min_items <= max_items
        if min_items and items and not items.can_occur(memo):
            array_possible = False
        kinds = branch.types()
        values = branch.values()
        variants: list[tuple[str | None, tuple | None]] = []
        if values is not None:
            for key, literal in values.items():
                kind = key[0]
                if kind == "object":
                    if not required <= literal.keys() or len(literal) < minimum:
                        continue
                    if maximum is not None and len(literal) > maximum:
                        continue
                    if allowed is not None and not literal.keys() <= allowed:
                        continue
                if kind == "array":
                    if len(literal) < min_items or (
                        max_items is not None and len(literal) > max_items
                    ):
                        continue
                if kind == "integer" and kinds and "number" in kinds and "integer" not in kinds:
                    kind = "number"
                variants.append((kind, key))
        elif kinds:
            variants.extend((kind, None) for kind in sorted(kinds))
        else:
            variants.append((None, None))
        for kind, value in variants:
            # Without a type, a child can still be a scalar even when its
            # object or array constraints are contradictory.
            check_object = kind == "object" or (kind is None and not checking_child)
            shape = _Shape(
                kind, required, properties, None if max_items == 0 else items,
                value, branch, allowed,
            )
            if (check_object and not possible) or (kind == "array" and not array_possible):
                # Preserve diagnostics for a sole contradictory declaration.
                # It cannot witness a child value or a oneOf alternative.
                if not checking_child and not branch.excluded:
                    blocked.append(shape)
            else:
                shapes.append(shape)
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
    offers = _shapes(actual, provider=True)
    if not choices and offers and any(b.excluded for b in expected.branches()):
        return _Failure(mismatch="No exclusive oneOf alternative accepts the response")
    for offered in (variant for shape in offers for variant in shape.offers(choices)):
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
    ambiguous = False
    for wanted in choices:
        if wanted.kind and kind and wanted.kind != kind:
            # An integral literal is also a number. Keep the original mismatch
            # when both contracts explicitly declare different numeric types.
            if {wanted.kind, kind} != {"integer", "number"}:
                continue
            if wanted.branch.types() and offered.branch.types():
                continue
            if kind == "number" and (not offered.value or offered.value[0] != "integer"):
                continue
        attempt = _Failure()
        if (
            wanted.value is not None and offered.value is not None
            and wanted.value != offered.value
        ):
            attempt.mismatch = "Value mismatch: incompatible const or enum"
        if kind == "object":
            for name in wanted.required - offered.properties.keys():
                attempt.missing.add(_field_path(prefix, name))
            common = wanted.properties.keys() & offered.properties.keys()
            for name in sorted(common):
                attempt.update(_compare_schemas(
                    wanted.properties[name], offered.properties[name],
                    _field_path(prefix, name), seen,
                ))
        if kind == "array" and wanted.items and offered.items:
            attempt.update(_compare_schemas(
                wanted.items, offered.items, prefix + "[]", seen,
            ))
        if not attempt:
            if kind == "object" and offered.overlaps(wanted):
                ambiguous = True
                continue
            return attempt
        attempts.append(attempt)

    if ambiguous:
        return _Failure(mismatch="Multiple oneOf alternatives match the response")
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
        return _Failure(missing=shared, mismatch=applicable[0].mismatch)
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
