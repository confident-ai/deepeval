import os

import pytest

from bencheval.dataset.golden import Golden
from bencheval.synthesizer.synthesizer import Synthesizer
from tests.test_core.test_synthesizer.helpers import make_synthesizer


def _synthesizer_with_goldens() -> Synthesizer:
    synthesizer = make_synthesizer()
    synthesizer.synthetic_goldens = [
        Golden(input="What is BenchEval?", expected_output="An eval library.")
    ]
    return synthesizer


@pytest.mark.parametrize(
    "file_type, expected_extension",
    [("JSON", "json"), ("Csv", "csv"), ("JSONL", "jsonl")],
)
def test_save_as_accepts_file_type_in_any_case(
    tmp_path, file_type, expected_extension
):
    synthesizer = _synthesizer_with_goldens()

    path = synthesizer.save_as(
        file_type=file_type,
        directory=str(tmp_path),
        file_name="goldens",
        quiet=True,
    )

    assert os.path.basename(path) == f"goldens.{expected_extension}"
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


def test_save_as_invalid_file_type_lists_the_valid_ones(tmp_path):
    synthesizer = _synthesizer_with_goldens()

    with pytest.raises(ValueError) as exc_info:
        synthesizer.save_as(file_type="xml", directory=str(tmp_path))

    assert (
        str(exc_info.value)
        == "Invalid file type. Available file types to save as: "
        "csv, json, jsonl"
    )
