"""Regression tests for mock schema generation and local route loading."""

import json
from pathlib import Path
from unittest.mock import patch

from baton.mock import generate_instance, load_routes


def test_generate_instance_decodes_component_name() -> None:
    components = {"schemas": {"tile/~blue": {"const": "cobalt"}}}
    schema = {"$ref": "#/components/schemas/tile~1~0blue"}

    assert generate_instance(schema, components) == "cobalt"


def test_all_of_intersects_integer_bounds() -> None:
    bounds = [
        {"minimum": 5, "maximum": 15},
        {"minimum": 2, "maximum": 10},
        {"minimum": 3, "maximum": 12},
    ]
    for parts in (bounds, bounds[::-1]):
        schema = {"type": "integer", "allOf": parts}
        with patch("baton.mock.random.randint", return_value=7) as randint:
            assert generate_instance(schema) == 7

        randint.assert_called_once()
        lower, upper = randint.call_args.args
        assert lower == 5
        assert upper == 10


def test_generate_instance_fills_minimum_map_size() -> None:
    schema = {
        "type": "object",
        "minProperties": 3,
        "additionalProperties": {"const": "blue"},
    }

    result = generate_instance(schema)

    assert len(result) == 3
    assert set(result.values()) == {"blue"}


def test_load_routes_ignores_path_metadata_and_reads_201(tmp_path: Path) -> None:
    path = tmp_path / "tiles.json"
    created = {
        "description": "Tile created",
        "content": {"application/json": {"example": {"id": 42}}},
    }
    item = {
        "parameters": [{"name": "color", "in": "query", "schema": {"type": "string"}}],
        "x-label": "tiles",
        "post": {"responses": {"201": created}},
    }
    path.write_text(json.dumps({"openapi": "3.0.3", "paths": {"/tiles": item}}))

    assert load_routes(str(path)) == {"/tiles": {"POST": {"id": 42}}}


def test_load_routes_returns_empty_table_for_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"paths":')

    assert load_routes(str(path)) == {}
