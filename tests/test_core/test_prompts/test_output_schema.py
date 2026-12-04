from typing import List, Optional

import pytest
from pydantic import BaseModel

from deepeval.prompt.api import SchemaDataType
from deepeval.prompt.utils import (
    construct_output_schema,
    output_schema_to_json_schema,
)


class NestedOutput(BaseModel):
    count: int


class LegacyOptionals(BaseModel):
    integer: Optional[int] = None
    number: Optional[float] = None
    boolean: Optional[bool] = None
    text: Optional[str] = None
    nested: Optional[NestedOutput] = None
    items: Optional[List[NestedOutput]] = None
    builtin_items: Optional[list[NestedOutput]] = None


class ModernOptionals(BaseModel):
    integer: int | None = None
    number: float | None = None
    boolean: bool | None = None
    text: str | None = None
    nested: NestedOutput | None = None
    items: List[NestedOutput] | None = None
    builtin_items: list[NestedOutput] | None = None


@pytest.mark.parametrize("model", [LegacyOptionals, ModernOptionals])
@pytest.mark.parametrize(
    "name,expected_type",
    [
        ("integer", SchemaDataType.INTEGER),
        ("number", SchemaDataType.FLOAT),
        ("boolean", SchemaDataType.BOOLEAN),
        ("text", SchemaDataType.STRING),
        ("nested", SchemaDataType.OBJECT),
        ("items", SchemaDataType.ARRAY),
        ("builtin_items", SchemaDataType.ARRAY),
    ],
)
def test_optional_output_fields_preserve_their_types(
    model, name, expected_type
):
    schema = construct_output_schema(model)
    assert schema is not None
    assert schema.fields is not None
    root = next(field for field in schema.fields if field.name == name)
    assert root.type == expected_type.value
    assert root.required is False
    if expected_type in (SchemaDataType.OBJECT, SchemaDataType.ARRAY):
        assert any(field.parent_id == root.id for field in schema.fields)

    legacy_schema = construct_output_schema(LegacyOptionals)
    assert (
        output_schema_to_json_schema(schema)["properties"][name]
        == output_schema_to_json_schema(legacy_schema)["properties"][name]
    )
