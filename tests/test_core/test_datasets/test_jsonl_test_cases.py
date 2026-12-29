import json

import pytest

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import ConversationalTestCase, LLMTestCase, ToolCall


def test_jsonl_appends_test_cases_with_custom_keys(tmp_path):
    path = tmp_path / "cases.jsonl"
    row = {
        "question": "weather?",
        "answer": "rain",
        "tools_called": [{"name": "forecast"}],
        "additional_metadata": {"city": "Tokyo"},
        "context": ["weather report"],
    }
    path.write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")
    dataset = EvaluationDataset()
    dataset.add_test_case(LLMTestCase(input="existing"))

    dataset.add_test_cases_from_jsonl_file(
        str(path), input_key_name="question", actual_output_key_name="answer"
    )

    first, second = dataset.test_cases
    assert isinstance(first, LLMTestCase)
    assert isinstance(second, LLMTestCase)
    assert first.input == "existing"
    assert second.input == "weather?"
    assert second.actual_output == "rain"
    assert second.tools_called == [
        ToolCall(name="forecast", input_parameters=None)
    ]
    assert second.metadata == {"city": "Tokyo"}
    assert second.context == ["weather report"]
    assert second._dataset_rank == 1
    assert dataset.goldens == []


def test_jsonl_loads_conversational_test_cases(tmp_path):
    path = tmp_path / "chat.jsonl"
    row = {
        "scenario": "refund",
        "turns": [{"role": "user", "content": "Can I get a refund?"}],
    }
    path.write_text(json.dumps(row), encoding="utf-8")
    dataset = EvaluationDataset()

    dataset.add_test_cases_from_jsonl_file(str(path))

    [case] = dataset.test_cases
    assert isinstance(case, ConversationalTestCase)
    assert case.turns[0].content == "Can I get a refund?"
    assert dataset.goldens == []


def test_jsonl_imports_existing_dataset_exports(tmp_path):
    original = EvaluationDataset()
    original.add_test_case(
        LLMTestCase(
            input="q", actual_output="a", retrieval_context=["one", "two"]
        )
    )
    path = original.save_as("jsonl", str(tmp_path), include_test_cases=True)
    loaded = EvaluationDataset()

    loaded.add_test_cases_from_jsonl_file(path)

    [case] = loaded.test_cases
    assert isinstance(case, LLMTestCase)
    assert case.actual_output == "a"
    assert case.retrieval_context == ["one", "two"]


def test_bad_jsonl_line_does_not_append_partial_results(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        '{"input":"q","actual_output":"a"}\n\ninvalid', encoding="utf-8"
    )
    dataset = EvaluationDataset()

    with pytest.raises(ValueError, match="line 3"):
        dataset.add_test_cases_from_jsonl_file(str(path))

    assert dataset.test_cases == []


def test_jsonl_preserves_custom_columns_from_goldens(tmp_path):
    columns = {"CustomerTier": "paid"}
    golden = Golden.model_validate(
        {
            "input": "q",
            "actual_output": "a",
            "custom_column_key_values": columns,
        }
    )
    path = EvaluationDataset(goldens=[golden]).save_as("jsonl", str(tmp_path))
    loaded = EvaluationDataset()

    loaded.add_test_cases_from_jsonl_file(path)

    [case] = loaded.test_cases
    assert isinstance(case, LLMTestCase)
    assert case.custom_column_key_values == columns
