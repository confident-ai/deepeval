from typing import List, Optional

import pytest
from pydantic import BaseModel

from deepeval.prompt import Prompt
from deepeval.prompt.utils import (
    construct_output_schema,
    output_schema_to_json_schema,
)


class Node(BaseModel):
    child: Optional["Node"] = None


class Tree(BaseModel):
    children: List["Tree"]


class NestedTree(BaseModel):
    children: List[List["NestedTree"]]


@pytest.mark.parametrize("schema", [Node, Tree, NestedTree])
def test_recursive_output_schema_fails_before_push(schema, monkeypatch):
    monkeypatch.setattr(
        "deepeval.prompt.prompt.Api",
        lambda **kwargs: pytest.fail("Unexpected API call"),
    )
    prompt = Prompt(alias="example", text_template="Question")

    with pytest.raises(ValueError, match="recursive.*" + schema.__name__):
        prompt.push(output_schema=schema, _verbose=False)


def test_reusing_a_model_in_sibling_fields_is_not_recursive():
    class Address(BaseModel):
        city: str

    class Route(BaseModel):
        start: Address
        stops: List[Address]

    schema = output_schema_to_json_schema(construct_output_schema(Route))
    fields = schema["properties"]
    assert fields["start"]["properties"]["city"] == {"type": "string"}
    assert fields["stops"]["items"] == fields["start"]
