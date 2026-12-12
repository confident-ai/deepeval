import pytest

pytest.importorskip("pandas")

from deepeval.dataset import EvaluationDataset


def _write(tmp_path, rows):
    path = tmp_path / "data.csv"
    path.write_text("input,actual_output,expected_output\n" + rows)
    return str(path)


def test_goldens_csv_keeps_numeric_looking_text(tmp_path):
    path = _write(tmp_path, "q1,3.10,3.10\nq2,007,007\n")
    dataset = EvaluationDataset()
    dataset.add_goldens_from_csv_file(path)
    assert [g.expected_output for g in dataset.goldens] == ["3.10", "007"]
    assert [g.actual_output for g in dataset.goldens] == ["3.10", "007"]


def test_goldens_csv_all_integer_expected_output(tmp_path):
    path = _write(tmp_path, "q1,0,0\nq2,42,42\n")
    dataset = EvaluationDataset()
    dataset.add_goldens_from_csv_file(path)
    assert [g.expected_output for g in dataset.goldens] == ["0", "42"]


def test_test_cases_csv_keeps_numeric_looking_text(tmp_path):
    path = _write(tmp_path, "q1,3.10,3.10\nq2,007,007\n")
    dataset = EvaluationDataset()
    dataset.add_test_cases_from_csv_file(
        path, input_col_name="input", actual_output_col_name="actual_output"
    )
    assert [t.expected_output for t in dataset.test_cases] == ["3.10", "007"]
    assert [t.actual_output for t in dataset.test_cases] == ["3.10", "007"]
