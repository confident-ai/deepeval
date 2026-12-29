import json

import pytest

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.dataset.utils import (
    convert_goldens_to_test_cases,
    convert_test_cases_to_goldens,
)
from deepeval.test_case import LLMTestCase


def test_source_file_survives_both_conversions():
    golden = Golden.model_validate(
        {"input": "question", "source_file": "guide.pdf"}
    )
    case = convert_goldens_to_test_cases([golden])[0]

    assert case.source_file == "guide.pdf"
    assert convert_test_cases_to_goldens([case])[0].source_file == "guide.pdf"


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_reimport_test_case_sources(tmp_path, fmt):
    dataset = EvaluationDataset()
    for source in ("日本語.pdf", None):
        dataset.add_test_case(
            LLMTestCase(
                input="question", actual_output="answer", source_file=source
            )
        )
    path = dataset.save_as(fmt, str(tmp_path), include_test_cases=True)
    loaded = EvaluationDataset()
    getattr(loaded, f"add_test_cases_from_{fmt}_file")(
        path, "input", "actual_output"
    )

    first, second = loaded.test_cases
    assert isinstance(first, LLMTestCase)
    assert isinstance(second, LLMTestCase)
    assert [first.source_file, second.source_file] == [
        "日本語.pdf",
        None,
    ]


def test_custom_source_field_names(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("q,a,document\nhello,world,one.pdf\n", encoding="utf-8")
    json_path = tmp_path / "data.json"
    json_path.write_text(
        json.dumps([{"q": "hello", "a": "world", "document": "two.pdf"}]),
        encoding="utf-8",
    )
    dataset = EvaluationDataset()
    dataset.add_test_cases_from_csv_file(
        str(csv_path), "q", "a", source_file_col_name="document"
    )
    dataset.add_test_cases_from_json_file(
        str(json_path), "q", "a", source_file_key_name="document"
    )

    first, second = dataset.test_cases
    assert isinstance(first, LLMTestCase)
    assert isinstance(second, LLMTestCase)
    assert [first.source_file, second.source_file] == [
        "one.pdf",
        "two.pdf",
    ]


@pytest.mark.parametrize("source", ["00123", "NA", "null"])
def test_csv_preserves_literal_source_names(tmp_path, source):
    path = tmp_path / "cases.csv"
    path.write_text(
        f"q,a,document,expected_output\nquestion,answer,{source},NA\n",
        encoding="utf-8",
    )
    dataset = EvaluationDataset()

    dataset.add_test_cases_from_csv_file(
        str(path), "q", "a", source_file_col_name="document"
    )

    [case] = dataset.test_cases
    assert isinstance(case, LLMTestCase)
    assert case.source_file == source
    assert case.expected_output is None
