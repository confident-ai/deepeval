from typing import List, Optional

import pytest
from pydantic import BaseModel, ValidationError

from deepeval.prompt.api import OutputSchema, OutputSchemaField, SchemaDataType
from deepeval.prompt.utils import (
    construct_base_model,
    construct_output_schema,
    output_schema_to_json_schema,
)


class _NestedOptional(BaseModel):
    label: str
    score: Optional[float] = None


class _ModelWithOptionals(BaseModel):
    name: str
    age: Optional[int] = None
    tags: Optional[List[str]] = None
    nested: Optional[_NestedOptional] = None


def test_construct_base_model_accepts_none_for_optional_fields():
    schema = construct_output_schema(_ModelWithOptionals)
    model_cls = construct_base_model(schema)

    parsed = model_cls.model_validate(
        {"name": "Alice", "age": None, "tags": None, "nested": None}
    )
    assert parsed.name == "Alice"
    assert parsed.age is None
    assert parsed.tags is None
    assert parsed.nested is None

    omitted = model_cls.model_validate({"name": "Bob"})
    assert omitted.age is None
    assert omitted.tags is None
    assert omitted.nested is None

    nested_with_none = model_cls.model_validate(
        {"name": "Carol", "nested": {"label": "ok", "score": None}}
    )
    assert nested_with_none.nested.label == "ok"
    assert nested_with_none.nested.score is None

    populated = model_cls.model_validate(
        {
            "name": "Dana",
            "age": 30,
            "tags": ["a", "b"],
            "nested": {"label": "high", "score": 1.5},
        }
    )
    assert populated.age == 30
    assert populated.tags == ["a", "b"]
    assert populated.nested.score == 1.5

    null_schema = OutputSchema(
        name="WithNullField",
        fields=[
            OutputSchemaField(
                id="n1",
                name="empty",
                type=SchemaDataType.NULL,
                required=False,
            )
        ],
    )
    null_model = construct_base_model(null_schema)
    assert null_model.model_validate({"empty": None}).empty is None


def test_construct_base_model_keeps_required_and_type_validation():
    schema = construct_output_schema(_ModelWithOptionals)
    model_cls = construct_base_model(schema)

    with pytest.raises(ValidationError):
        model_cls.model_validate({"name": None})

    with pytest.raises(ValidationError):
        model_cls.model_validate({"name": "Alice", "age": "not-an-int"})


def test_output_schema_to_json_schema_normalizes_empty_parent_id():
    schema = OutputSchema(
        name="EmptyParentId",
        fields=[
            OutputSchemaField(
                id="root-1",
                name="title",
                type=SchemaDataType.STRING,
                required=True,
                parent_id="",
            ),
            OutputSchemaField(
                id="root-2",
                name="meta",
                type=SchemaDataType.OBJECT,
                required=False,
                parent_id="",
            ),
            OutputSchemaField(
                id="child-1",
                name="count",
                type=SchemaDataType.INTEGER,
                required=True,
                parent_id="root-2",
            ),
        ],
    )

    json_schema = output_schema_to_json_schema(schema)
    assert json_schema == {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "meta": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "additionalProperties": False,
                "required": ["count"],
            },
        },
        "additionalProperties": False,
        "required": ["title"],
    }
