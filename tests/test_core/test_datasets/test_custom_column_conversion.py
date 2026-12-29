import pytest

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.dataset.utils import (
    convert_goldens_to_test_cases,
    convert_test_cases_to_goldens,
)
from deepeval.test_case import LLMTestCase


@pytest.mark.parametrize(
    "columns", [None, {}, {"Team": "Support", "Region": "東京"}]
)
def test_custom_columns_survive_conversion_in_both_directions(columns):
    case = LLMTestCase(input="question", custom_column_key_values=columns)
    golden = Golden.model_validate(
        {"input": "question", "custom_column_key_values": columns}
    )

    converted_golden = convert_test_cases_to_goldens([case])[0]
    converted_case = convert_goldens_to_test_cases([golden])[0]

    assert converted_golden.custom_column_key_values == columns
    assert converted_case.custom_column_key_values == columns


@pytest.mark.parametrize("file_type", ["json", "jsonl", "csv"])
def test_export_includes_test_case_custom_columns(tmp_path, file_type):
    columns = {"Team": "Support", "Region": "東京"}
    dataset = EvaluationDataset()
    dataset.add_test_case(
        LLMTestCase(
            input="question",
            actual_output="answer",
            custom_column_key_values=columns,
        )
    )
    path = dataset.save_as(file_type, str(tmp_path), include_test_cases=True)

    reloaded = EvaluationDataset()
    getattr(reloaded, f"add_goldens_from_{file_type}_file")(path)

    assert reloaded.goldens[0].custom_column_key_values == columns
