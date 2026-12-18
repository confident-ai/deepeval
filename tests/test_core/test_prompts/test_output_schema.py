from typing import List, Optional

import pytest
from pydantic import BaseModel, ValidationError

from deepeval.prompt.api import OutputSchema, OutputSchemaField, SchemaDataType
from deepeval.prompt.utils import (
    construct_base_model,
    construct_output_schema,
)


class _Address(BaseModel):
    city: str
    zip_code: Optional[str] = None


class _UserProfile(BaseModel):
    name: str
    nickname: Optional[str] = None
    tags: Optional[List[str]] = None
    address: Optional[_Address] = None


def test_construct_base_model_optional_fields_accept_none_and_omission():
    schema = construct_output_schema(_UserProfile)
    model_cls = construct_base_model(schema)

    omitted = model_cls.model_validate({"name": "Ada"})
    assert omitted.name == "Ada"
    assert omitted.nickname is None
    assert omitted.tags is None
    assert omitted.address is None

    explicit_nulls = model_cls.model_validate_json(
        '{"name": "Ada", "nickname": null, "tags": null, "address": null}'
    )
    assert explicit_nulls.name == "Ada"
    assert explicit_nulls.nickname is None
    assert explicit_nulls.tags is None
    assert explicit_nulls.address is None


def test_construct_base_model_nested_optional_fields_accept_none():
    schema = construct_output_schema(_UserProfile)
    model_cls = construct_base_model(schema)

    parsed = model_cls.model_validate_json(
        '{"name": "Ada", "address": {"city": "Taipei", "zip_code": null}}'
    )
    assert parsed.address is not None
    assert parsed.address.city == "Taipei"
    assert parsed.address.zip_code is None

    parsed_with_value = model_cls.model_validate(
        {
            "name": "Ada",
            "nickname": "A",
            "tags": ["ai", "eval"],
            "address": {"city": "Taipei", "zip_code": "100"},
        }
    )
    assert parsed_with_value.nickname == "A"
    assert parsed_with_value.tags == ["ai", "eval"]
    assert parsed_with_value.address.zip_code == "100"


def test_construct_base_model_required_fields_still_reject_none_and_missing():
    schema = construct_output_schema(_UserProfile)
    model_cls = construct_base_model(schema)

    with pytest.raises(ValidationError):
        model_cls.model_validate({})

    with pytest.raises(ValidationError):
        model_cls.model_validate({"name": None})

    with pytest.raises(ValidationError):
        model_cls.model_validate({"name": "Ada", "address": {"city": None}})


def test_construct_base_model_optional_fields_emit_nullable_json_schema():
    schema = construct_output_schema(_UserProfile)
    model_cls = construct_base_model(schema)
    json_schema = model_cls.model_json_schema()

    nickname_schema = json_schema["properties"]["nickname"]
    assert {"type": "null"} in nickname_schema["anyOf"]
    assert {"type": "string"} in nickname_schema["anyOf"]

    zip_schema = json_schema["$defs"]["address"]["properties"]["zip_code"]
    assert {"type": "null"} in zip_schema["anyOf"]
    assert {"type": "string"} in zip_schema["anyOf"]


def test_construct_base_model_null_and_round_trip():
    raw_schema = OutputSchema(
        name="NullFieldModel",
        fields=[
            OutputSchemaField(
                id="1",
                name="empty",
                type=SchemaDataType.NULL,
                required=False,
            )
        ],
    )
    null_model = construct_base_model(raw_schema)
    assert null_model.model_validate({"empty": None}).empty is None

    schema = construct_output_schema(_UserProfile)
    rebuilt_model = construct_base_model(schema)
    round_tripped = construct_output_schema(rebuilt_model)

    original_by_name = {(f.name, f.type, f.required) for f in schema.fields}
    round_tripped_by_name = {
        (f.name, f.type, f.required) for f in round_tripped.fields
    }
    assert round_tripped_by_name == original_by_name
