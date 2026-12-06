from typing import List, Optional

import pytest
from pydantic import BaseModel

from deepeval.prompt.api import SchemaDataType
from deepeval.prompt.utils import (
    construct_output_schema,
    output_schema_to_json_schema,
)


class _NestedItem(BaseModel):
    count: int


class _LegacyOptionalArrayModel(BaseModel):
    ints: List[Optional[int]]
    floats: List[Optional[float]]
    bools: List[Optional[bool]]
    nested: List[Optional[_NestedItem]]
    nested_arrays: List[Optional[List[Optional[int]]]]


class _ModernOptionalArrayModel(BaseModel):
    ints: list[int | None]
    floats: list[float | None]
    bools: list[bool | None]
    nested: list[_NestedItem | None]
    nested_arrays: list[list[int | None] | None]


@pytest.mark.parametrize(
    "model", [_LegacyOptionalArrayModel, _ModernOptionalArrayModel]
)
def test_optional_array_items_preserve_inner_types(model):
    schema = construct_output_schema(model)
    assert schema is not None

    children_by_parent = {}
    for field in schema.fields:
        children_by_parent.setdefault(field.parent_id, []).append(field)
    root_by_name = {f.name: f for f in children_by_parent[None]}

    assert root_by_name["ints"].type == SchemaDataType.ARRAY.value
    assert (
        children_by_parent[root_by_name["ints"].id][0].type
        == SchemaDataType.INTEGER.value
    )

    assert root_by_name["floats"].type == SchemaDataType.ARRAY.value
    assert (
        children_by_parent[root_by_name["floats"].id][0].type
        == SchemaDataType.FLOAT.value
    )

    assert root_by_name["bools"].type == SchemaDataType.ARRAY.value
    assert (
        children_by_parent[root_by_name["bools"].id][0].type
        == SchemaDataType.BOOLEAN.value
    )

    nested_item_field = children_by_parent[root_by_name["nested"].id][0]
    assert nested_item_field.type == SchemaDataType.OBJECT.value
    assert children_by_parent[nested_item_field.id][0].name == "count"
    assert (
        children_by_parent[nested_item_field.id][0].type
        == SchemaDataType.INTEGER.value
    )

    outer_arr_item = children_by_parent[root_by_name["nested_arrays"].id][0]
    assert outer_arr_item.type == SchemaDataType.ARRAY.value
    assert (
        children_by_parent[outer_arr_item.id][0].type
        == SchemaDataType.INTEGER.value
    )

    json_schema = output_schema_to_json_schema(schema)
    props = json_schema["properties"]
    assert props["ints"]["items"]["type"] == "integer"
    assert props["floats"]["items"]["type"] == "number"
    assert props["bools"]["items"]["type"] == "boolean"
    assert props["nested"]["items"]["type"] == "object"
    assert props["nested"]["items"]["properties"]["count"]["type"] == "integer"
    assert props["nested_arrays"]["items"]["type"] == "array"
    assert props["nested_arrays"]["items"]["items"]["type"] == "integer"
