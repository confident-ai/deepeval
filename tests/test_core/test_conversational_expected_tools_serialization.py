from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from uuid import UUID

import pytest

from deepeval.dataset import ConversationalGolden, EvaluationDataset, Golden
from deepeval.test_case import ToolCall


def read_record(path, file_type):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data[0] if file_type == "json" else data


@pytest.mark.parametrize("file_type", ["json", "jsonl"])
@pytest.mark.parametrize(
    "value, serialized",
    [
        (date(2026, 12, 4), "2026-12-04"),
        (
            datetime(2026, 12, 4, 8, 30, tzinfo=timezone.utc),
            "2026-12-04T08:30:00Z",
        ),
        (Decimal("12.50"), "12.50"),
        (
            UUID("12345678-1234-5678-1234-567812345678"),
            "12345678-1234-5678-1234-567812345678",
        ),
    ],
)
def test_conversational_expected_tools_use_json_values(
    tmp_path, file_type, value, serialized
):
    tool = ToolCall(
        name="reserve",
        input_parameters={"value": value},
        output={"value": value},
        turn=0,
    )
    expected_tools = [
        {
            "name": "reserve",
            "type": "FUNCTION",
            "inputParameters": {"value": serialized},
            "output": {"value": serialized},
            "turn": 0,
        }
    ]
    for golden in [
        Golden(
            input="Reserve an item", expected_tools=[tool], multimodal=False
        ),
        ConversationalGolden(
            scenario="Reserve an item",
            expected_outcome="The item is reserved",
            user_description=None,
            expected_tools=[tool],
            multimodal=False,
        ),
    ]:
        dataset = EvaluationDataset(goldens=[golden])
        path = dataset.save_as(file_type, str(tmp_path))
        assert read_record(path, file_type)["expected_tools"] == expected_tools

        loaded = EvaluationDataset()
        loader = getattr(loaded, f"add_goldens_from_{file_type}_file")
        loader(path)
        loaded_tools = loaded.goldens[0].expected_tools
        assert loaded_tools is not None
        assert loaded_tools[0].input_parameters == {"value": serialized}
        assert loaded_tools[0].output == {"value": serialized}
        assert loaded_tools[0].turn == 0


@pytest.mark.parametrize("file_type", ["json", "jsonl"])
@pytest.mark.parametrize(
    "tools, expected",
    [
        (None, None),
        ([], []),
        (
            [ToolCall(name="reserve", input_parameters=None)],
            [{"name": "reserve", "type": "FUNCTION"}],
        ),
    ],
)
def test_conversational_expected_tools_preserve_optional_values(
    tmp_path, file_type, tools, expected
):
    golden = ConversationalGolden(
        scenario="Reserve an item",
        expected_outcome="The item is reserved",
        user_description=None,
        expected_tools=tools,
        multimodal=False,
    )
    path = EvaluationDataset(goldens=[golden]).save_as(file_type, str(tmp_path))
    assert read_record(path, file_type)["expected_tools"] == expected
