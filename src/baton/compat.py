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
        # Aliases share PyYAML's cache. Read names directly from their scalar
        # nodes, but let the loader construct (and reuse) the original children.
        def as_name(name):
            if isinstance(name, yaml.ScalarNode):
                return name.value
            return self.construct_object(name, deep)

        # Object keys inside const and enum are field names too. Keep a
        # separate cache so aliases still work in ordinary scalar contexts.
        literals = {}

        def literal(value):
            if value in literals:
                return literals[value]
            if value.tag == "tag:yaml.org,2002:map":
                self.flatten_mapping(value)
                mapping = literals[value] = {}
                mapping.update((as_name(k), literal(v)) for k, v in value.value)
                return mapping
            if value.tag == "tag:yaml.org,2002:seq":
                sequence = literals[value] = []
                sequence.extend(literal(v) for v in value.value)
                return sequence
            return self.construct_object(value, deep)

        self.flatten_mapping(node)
        mappings = ("properties", "patternProperties", "schemas", "$defs")
        result = {}
        for key, value in node.value:
            name = self.construct_object(key, deep)
            if name in mappings and value.tag == "tag:yaml.org,2002:map":
                self.flatten_mapping(value)
                result[name] = {
                    as_name(k): self.construct_object(child, deep) for k, child in value.value
                }
            elif name in ("required", "type") and value.tag == "tag:yaml.org,2002:seq":
                result[name] = [as_name(n) for n in value.value]
            elif name in ("const", "enum"):
                result[name] = literal(value)
            elif name == "type" and value.value == "null":
                result[name] = "null"
            else:
                result[name] = self.construct_object(value, deep)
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


_Identity = frozenset[int | tuple[int, ...]]


@dataclass
class _Branch:
    """Conjunctive constraints at one location in one choice of alternatives."""

    parts: tuple[dict, ...] = ()
    # Each rule constrains names outside its own evaluated property set.
    restrictions: tuple[tuple[tuple[dict, ...], Any], ...] = ()
    excluded: tuple[_Branch, ...] = ()

    @classmethod
    def from_node(cls, node: dict) -> _Branch:
        branch = cls((node,))
        if "additionalProperties" in node:
            branch.restrictions = ((branch.parts, node["additionalProperties"]),)
        return branch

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

    def item_rules(self) -> tuple[Any, ...]:
        return tuple(p["items"] for p in self.parts if "items" in p)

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

    def accepts_type(self, kind: str | None) -> bool:
        kinds = self.types()
        return kinds is None or kind in kinds or (kind == "integer" and "number" in kinds)

    def covers_scalars(self, kind: str | None = None, value: tuple | None = None) -> bool:
        """Check one scalar kind, or all scalar kinds if no type is declared."""
        if not self.accepts_type(kind):
            return False
        options = self.values()
        if self.excluded or (options is not None and value not in options):
            return False
        predicates = {"not", "if", "anyOf"}
        if kind in (None, "string"):
            predicates.update(("minLength", "maxLength", "pattern", "format"))
        if kind in (None, "number", "integer"):
            predicates.update((
                "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
            ))
        return not any(predicates.intersection(part) for part in self.parts)

    def finite_names(
        self, document: _Document, memo: dict[_Identity, bool],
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
            minimum, maximum = self.limits("Length")
            result = {
                key: value for key, value in result.items()
                if not isinstance(value, str) or (
                    minimum <= len(value) and (maximum is None or len(value) <= maximum)
                )
            }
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
        if allowed and "string" in allowed:
            minimum, maximum = self.limits("Length")
            if maximum is not None and minimum > maximum:
                allowed.remove("string")
        return allowed


class _Document:
    """Local references are relative to the enclosing schema resource."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.legacy = str(spec.get("openapi", "")).startswith("3.0.")
        self.resources: dict[int, dict] = {}
        self.anchors: dict[tuple[int, str], dict] = {}
        self.literals: dict[int, _Branch] = {}
        if not self.legacy:
            self._index(spec, spec, set())

    def literal(self, value: Any) -> _Branch:
        """Keep synthesized nodes alive for the document's identity-based recursion checks."""
        key = id(value)
        if key not in self.literals:
            exact: dict[str, Any] = {"const": value}
            if isinstance(value, dict):
                exact.update(
                    properties={k: {"const": v} for k, v in value.items()},
                    required=list(value), additionalProperties=False,
                )
            elif isinstance(value, list):
                exact["minItems"] = exact["maxItems"] = len(value)
                if value:
                    exact["items"] = {"enum": value}
            self.literals[key] = _Branch.from_node(exact)
        return self.literals[key]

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
    branches = [_Branch.from_node(node)]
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
    excluded: tuple[tuple[Any, ...], ...] = ()

    def singleton(self, branch: _Branch) -> _Schema:
        # With exactly one item, matching another option's item rules forces
        # the whole array to match it. A longer array could mix different items.
        excluded = []
        for other in branch.excluded:
            if not other.accepts_type("array"):
                continue
            minimum, maximum = other.limits("Items")
            if minimum > 1 or maximum == 0 or other.excluded or other.values() is not None:
                continue
            excluded.append(other.item_rules())
        return replace(self, excluded=tuple(excluded))

    def identity(self) -> _Identity:
        # A bare reference and its target describe the same recursion step.
        identities: set[int | tuple[int, ...]] = {
            tuple(map(id, rules)) for rules in self.excluded
        }
        for node in self.nodes:
            visited = set()
            while self.document.reference_only(node) and id(node) not in visited:
                visited.add(id(node))
                node = self.document.resolve(node)
            identities.add(id(node))
        return frozenset(identities)

    def can_occur(self, memo: dict[_Identity, bool]) -> bool:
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
        excluded = tuple(
            other for rules in self.excluded
            for other in _Schema(self.document, rules).branches()
        )
        for parts in product(*groups):
            branch = _Branch(excluded=excluded)
            for part in parts:
                branch = branch.combine(part)
            values = branch.values()
            if branch.types() == set() or values == {}:
                continue
            # Container literals fix the field set or the items and length.
            # Apply those constraints before checking each option for overlap.
            if values and any(k[0] in ("object", "array") for k in values):
                result.extend(branch.combine(self.document.literal(v)) for v in values.values())
            else:
                result.append(branch)
        return result


@dataclass(frozen=True)
class _ArrayLengths:
    """Array counts in a branch, less those covered by other oneOf options."""

    minimum: int
    maximum: int | None
    excluded: tuple[_ArrayLengths, ...] = ()

    def contains(self, count: int) -> bool:
        return (
            self.minimum <= count
            and (self.maximum is None or count <= self.maximum)
            and not any(other.contains(count) for other in self.excluded)
        )

    def allows_at_least(self, minimum: int) -> bool:
        return self.contains(minimum) or any(
            n >= minimum and self.contains(n) for n in self.boundaries()
        )

    def boundaries(self) -> Iterator[int]:
        # Between successive boundaries the same alternatives apply, even
        # for unbounded arrays. Empty arrays never exercise an item schema.
        yield self.minimum
        if self.maximum is not None:
            yield self.maximum + 1
        for other in self.excluded:
            yield from other.boundaries()


@dataclass(frozen=True)
class _Coverage:
    """Prove that a competing oneOf option also accepts a response shape."""

    document: _Document
    memo: dict[_Identity, bool] = field(default_factory=dict)
    seen: frozenset = frozenset()

    def implied_by(self, source: _Schema, rules: tuple[Any, ...]) -> bool:
        # Identical reference text can refer to different schemas. Resolve
        # each side in its own document and guard only the current descent.
        other = _Schema(self.document, rules)
        pair = (source.identity(), other.identity())
        if pair[1] <= pair[0] or pair in self.seen:
            return True
        nested = replace(self, seen=self.seen | {pair})
        targets = other.branches()
        # Use the same feasible fields and counts as the main comparison.
        # A single conjunct can admit fields that another conjunct forbids.
        return all(
            any(nested.covers_shape(target, shape) for target in targets)
            for shape in _shapes(source, provider=True, memo=self.memo, seen=nested.seen)
        )

    def covers_shape(self, target: _Branch, shape: _Shape) -> bool:
        """A nested choice must accept the source and exclude its siblings."""
        supported = {
            "type", "nullable", "const", "enum", "allOf", "oneOf", "required", "properties",
            "minProperties", "maxProperties", "additionalProperties", "unevaluatedProperties",
            "patternProperties", "items", "minItems", "maxItems", "$ref", "$id", "$anchor",
            "$defs", "title", "description", "default", "example", "examples", "deprecated",
        }
        if any(part.keys() - supported for part in target.parts):
            return False
        kind = shape.kind
        if not target.accepts_type(kind):
            return False
        value = shape.value
        if kind == "object" and shape.allowed == set():
            value = _literal({})
        elif kind == "array" and not shape.lengths.allows_at_least(1):
            value = _literal([])
        elif kind == "null":
            value = _literal(None)
        options = target.values()
        if options is not None and value not in options:
            return False
        if kind != "object":
            for sibling in target.excluded:
                if kind is not None and not sibling.accepts_type(kind):
                    if kind != "number" or not sibling.accepts_type("integer"):
                        continue
                options = sibling.values()
                if value is None or options is None or value in options:
                    return False
        if kind in (None, "object") and shape.object_possible:
            if not self.covers_object(
                target, shape.required, shape.allowed, shape.properties,
                shape.branch.limits("Properties"),
            ):
                return False
        if kind in (None, "array"):
            lower, upper = shape.lengths.minimum, shape.lengths.maximum
            minimum, maximum = target.limits("Items")
            if lower < minimum or (maximum is not None and (upper is None or upper > maximum)):
                return False
            rules = target.item_rules()
            if rules and shape.items:
                return self.implied_by(shape.items, rules)
        return True

    def covers_object(
        self,
        other: _Branch,
        required: set[str],
        allowed: set[str] | None,
        properties: dict[str, _Schema],
        limits: tuple[int, int | None],
    ) -> bool:
        """Can we prove that every such object also matches another oneOf option?"""
        if not other.accepts_type("object"):
            return False
        lower, upper = limits
        lower = max(lower, len(required))
        if allowed is not None:
            upper = len(allowed) if upper is None else min(upper, len(allowed))
            if lower == len(allowed):
                required = allowed
        if upper == len(required):
            allowed = required
        if not other.required() <= required:
            return False
        # A nested oneOf option is exclusive only if its siblings cannot match.
        for sibling in other.excluded:
            if not sibling.accepts_type("object"):
                continue
            if allowed is not None and not sibling.required() <= allowed:
                continue
            low, high = sibling.limits("Properties")
            if (upper is None or low <= upper) and (high is None or high >= lower):
                return False
        values = other.values()
        if values is not None and (allowed != set() or _literal({}) not in values):
            return False
        minimum, maximum = other.limits("Properties")
        if lower < minimum:
            return False
        if maximum is not None and (upper is None or upper > maximum):
            return False
        if allowed is None:
            if other.restrictions or any(p.get("patternProperties") for p in other.parts):
                return False
            allowed = other.properties()
        for name in allowed:
            rules = tuple(r for r in other.rules(name) if r is not True and r != {})
            if rules and (
                name not in properties or not self.implied_by(properties[name], rules)
            ):
                return False
        return True

    def exclusive_object(
        self,
        branch: _Branch, required: set[str], properties: dict[str, _Schema],
        allowed: set[str] | None,
    ) -> bool:
        """Remove overlaps, including an option that covers just the empty object."""
        limits = branch.limits("Properties")
        for other in branch.excluded:
            if self.covers_object(other, required, allowed, properties, limits):
                return False
            # If omitting a field forces a second match, that field is mandatory
            # in every exclusive instance. The converse makes it unavailable.
            candidates = set(properties) if allowed is None else allowed
            for name in sorted(candidates - required):
                if allowed is not None and self.covers_object(
                    other, required, allowed - {name}, properties, limits,
                ):
                    required.add(name)
                elif self.covers_object(other, required | {name}, allowed, properties, limits):
                    properties.pop(name, None)
                    if allowed is not None:
                        allowed.remove(name)
        return True

    def array_lengths(
        self, branch: _Branch, items: _Schema, value: tuple | None,
    ) -> _ArrayLengths:
        minimum, maximum = branch.limits("Items")
        excluded = []
        for other in branch.excluded:
            if not other.accepts_type("array"):
                continue
            lengths = self.array_lengths(other, items, value)
            options = other.values()
            if options is not None and value not in options:
                if _literal([]) not in options:
                    continue
                lengths = replace(lengths, maximum=0)
            # Different item constraints can distinguish nonempty arrays of
            # the same length. Every item constraint accepts the empty array.
            rules = other.item_rules()
            if rules and not self.implied_by(items, rules):
                lengths = replace(lengths, maximum=0)
            excluded.append(lengths)
        return _ArrayLengths(minimum, maximum, tuple(excluded))


@dataclass
class _Shape:
    kind: str | None
    required: set[str]
    properties: dict[str, _Schema]
    items: _Schema | None
    value: tuple | None
    branch: _Branch
    allowed: set[str] | None
    object_possible: bool
    lengths: _ArrayLengths

    def alternatives(
        self, choices: list[_Shape], kind: str | None, coverage: _Coverage,
    ) -> Iterator[list[tuple[_Shape, bool]]]:
        """Group applicable alternatives, marking overlaps for successful matches."""
        if kind == "object":
            if self.object_possible:
                yield [(c, self.overlaps(c, coverage)) for c in choices if c.object_possible]
            return
        arrays = [c for c in choices if c.kind in (None, "array")]
        if kind != "array" or not self.items or not any(c.branch.excluded for c in arrays):
            yield [(c, False) for c in choices]
            return
        # The provider's own item constraints can also force a second match.
        candidates = [
            (c, coverage.array_lengths(c.branch, self.items, self.value))
            for c in arrays
        ]
        counts = {1, *self.lengths.boundaries()}
        for choice, limits in candidates:
            counts.update(choice.lengths.boundaries())
            counts.update(limits.boundaries())
        for count in sorted(counts):
            if count and self.lengths.contains(count):
                yield [
                    (c, not limits.contains(count)) for c, limits in candidates
                    if c.lengths.contains(count)
                ]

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

    def overlaps(self, wanted: _Shape, coverage: _Coverage) -> bool:
        limits = self.branch.limits("Properties")
        return any(
            coverage.covers_object(other, self.required, self.allowed, self.properties, limits)
            for other in wanted.branch.excluded
        )


def _shapes(
    schema: _Schema,
    *,
    provider: bool = False,
    memo: dict[_Identity, bool] | None = None,
    seen: frozenset = frozenset(),
) -> list[_Shape]:
    checking_child = memo is not None
    if memo is None:
        memo = {}
    coverage = _Coverage(schema.document, memo, seen)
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
            possible = coverage.exclusive_object(branch, required, properties, allowed)
        # Exclusivity can remove names or make optional names mandatory.
        # Only a closed object has a finite set of available property names.
        if maximum is not None and max(minimum, len(required)) > maximum:
            possible = False
        if allowed is not None and minimum > len(allowed):
            possible = False
        nodes = branch.item_rules()
        item_schema = _Schema(schema.document, nodes)
        min_items, max_items = branch.limits("Items")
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
        elif any(other.covers_scalars() for other in branch.excluded):
            # Two untyped structural alternatives both accept scalars. Only
            # objects and arrays can distinguish them, independently of each other.
            variants.extend([("object", None), ("array", None)])
        else:
            variants.append((None, None))
        for kind, value in variants:
            if kind not in (None, "object", "array") and any(
                other.covers_scalars(kind, value) for other in branch.excluded
            ):
                continue
            lengths = (
                coverage.array_lengths(branch, item_schema, value)
                if kind in (None, "array") else _ArrayLengths(0, 0)
            )
            items = item_schema
            nonempty = lengths.allows_at_least(1)
            if branch.excluded and nonempty and not lengths.allows_at_least(2):
                items = items.singleton(branch)
            if nonempty and value is not None:
                # Every element of a fixed array must satisfy its item rules.
                admitted = {s.value for s in _shapes(items, memo=memo, seen=seen)}
                nonempty = admitted.issuperset(value[1])
            elif nonempty and (nodes or items.excluded):
                nonempty = items.can_occur(memo)
            if not nonempty:
                lengths = replace(lengths, maximum=0)
            array_possible = lengths.contains(0) or nonempty
            compare_items = (provider or bool(nodes)) and (
                nonempty or (not array_possible and not branch.excluded)
            )
            shape = _Shape(
                kind, required, properties, items if compare_items else None, value, branch,
                allowed, object_possible=kind is not None or possible or not branch.excluded,
                lengths=lengths,
            )
            if (kind == "object" and not possible) or (kind == "array" and not array_possible):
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
    coverage = _Coverage(expected.document)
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
        offered_kinds = sorted(kinds) if offered.kind is None and kinds else [offered.kind]
        for kind in offered_kinds:
            for group in offered.alternatives(choices, kind, coverage):
                if not group and choices:
                    failure.update(_Failure(
                        mismatch="No exclusive oneOf alternative accepts the response",
                    ))
                else:
                    failure.update(_match_shape(group, offered, kind, prefix, seen))
    return failure


def _match_shape(
    choices: list[tuple[_Shape, bool]],
    offered: _Shape,
    kind: str | None,
    prefix: str,
    seen: frozenset,
) -> _Failure:
    attempts = []
    ambiguous = False
    for wanted, overlaps in choices:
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
            if overlaps:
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
            f"Type mismatch: expected '{choices[0][0].kind}', got '{kind}'"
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
