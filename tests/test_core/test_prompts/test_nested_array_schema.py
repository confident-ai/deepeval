from typing import List

import pytest
from pydantic import BaseModel, create_model

from deepeval.prompt.utils import (
    construct_base_model,
    construct_output_schema,
    output_schema_to_json_schema,
)


class Item(BaseModel):
    name: str


@pytest.mark.parametrize(
    "annotation, values, depth, leaf_type",
    [
        (list[list[int]], [[1, 2], [3]], 2, "integer"),
        (List[List[int]], [[1, 2], [3]], 2, "integer"),
        (list[list[float]], [[1.5], [2.5]], 2, "number"),
        (List[List[float]], [[1.5], [2.5]], 2, "number"),
        (list[list[bool]], [[True], [False]], 2, "boolean"),
        (List[List[bool]], [[True], [False]], 2, "boolean"),
        (list[list[str]], [["one"], ["two"]], 2, "string"),
        (List[List[str]], [["one"], ["two"]], 2, "string"),
        (list[list[list[int]]], [[[1], [2]], [[3]]], 3, "integer"),
        (List[List[List[int]]], [[[1], [2]], [[3]]], 3, "integer"),
        (list[list[Item]], [[{"name": "one"}]], 2, "object"),
        (List[List[Item]], [[{"name": "one"}]], 2, "object"),
        (list[int], [1, 2], 1, "integer"),
        (list[Item], [{"name": "one"}], 1, "object"),
    ],
)
def test_array_output_schema_preserves_every_dimension(
    annotation, values, depth, leaf_type
):
    model = create_model("NestedOutput", values=(annotation, ...))
    schema = construct_output_schema(model)
    json_schema = output_schema_to_json_schema(schema)
    value_schema = json_schema["properties"]["values"]
    for _ in range(depth):
        assert value_schema["type"] == "array"
        value_schema = value_schema["items"]
    assert value_schema["type"] == leaf_type
    if leaf_type == "object":
        assert value_schema["properties"] == {"name": {"type": "string"}}

    restored = construct_base_model(schema)
    assert restored.model_validate({"values": values}).model_dump() == {
        "values": values
    }
