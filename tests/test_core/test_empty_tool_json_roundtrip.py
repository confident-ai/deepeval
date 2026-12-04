import json

import pytest

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.dataset.utils import convert_goldens_to_test_cases
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ToolCall


class OfflineModel(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self):
        return "offline"

    def generate(self, *args, **kwargs):
        raise AssertionError("This evaluation must not call a model")

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("This evaluation must not call a model")


@pytest.mark.parametrize("file_type", ["json", "jsonl"])
@pytest.mark.parametrize(
    "called, expected",
    [
        (None, None),
        ([], []),
        ([], [ToolCall(name="search", input_parameters=None)]),
        ([ToolCall(name="search", input_parameters=None)], []),
        (
            [ToolCall(name="search", input_parameters=None)],
            [ToolCall(name="search", input_parameters=None)],
        ),
    ],
)
def test_json_roundtrip_preserves_empty_and_unspecified_tools(
    tmp_path, file_type, called, expected
):
    original = Golden.model_validate(
        {
            "input": "Say hello",
            "actual_output": "Hello",
            "tools_called": called,
            "expected_tools": expected,
        }
    )
    path = EvaluationDataset(goldens=[original]).save_as(
        file_type, str(tmp_path)
    )
    loaded = EvaluationDataset()
    getattr(loaded, f"add_goldens_from_{file_type}_file")(path)
    golden = loaded.goldens[0]
    assert isinstance(golden, Golden)
    assert golden.tools_called == called
    assert golden.expected_tools == expected


@pytest.mark.parametrize("value, expected", [("", None), ("[]", [])])
def test_jsonl_string_tool_cells_remain_supported(tmp_path, value, expected):
    path = tmp_path / "goldens.jsonl"
    path.write_text(
        json.dumps(
            {
                "input": "Say hello",
                "tools_called": value,
                "expected_tools": value,
            }
        ),
        encoding="utf-8",
    )
    dataset = EvaluationDataset()
    dataset.add_goldens_from_jsonl_file(str(path))
    golden = dataset.goldens[0]
    assert isinstance(golden, Golden)
    assert golden.tools_called == expected
    assert golden.expected_tools == expected


@pytest.mark.parametrize("file_type", ["json", "jsonl", "csv"])
def test_no_tool_expectation_can_be_evaluated_after_reload(tmp_path, file_type):
    original = Golden.model_validate(
        {
            "input": "Say hello",
            "actual_output": "Hello",
            "tools_called": [],
            "expected_tools": [],
        }
    )
    path = EvaluationDataset(goldens=[original]).save_as(
        file_type, str(tmp_path)
    )
    loaded = EvaluationDataset()
    getattr(loaded, f"add_goldens_from_{file_type}_file")(path)
    for golden in [original, loaded.goldens[0]]:
        test_case = convert_goldens_to_test_cases([golden])[0]
        metric = ToolCorrectnessMetric(
            model=OfflineModel(), async_mode=False, eval_mode="llm"
        )
        assert metric.measure(test_case, _show_indicator=False) == 1.0
