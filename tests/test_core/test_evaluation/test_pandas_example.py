import pandas as pd

from examples.evaluation import evaluate_dataframe


def test_write_scores_by_position_with_duplicate_labels(monkeypatch):
    frame = pd.DataFrame(
        {
            "input": ["same question", "same question"],
            "actual_output": ["correct", "wrong"],
            "expected_output": ["correct", "correct"],
            "context": [["first"], ["second"]],
        },
        index=["duplicate", "duplicate"],
    )
    before = frame.copy()
    evaluate = evaluate_dataframe.evaluate

    def reverse_results(**kwargs):
        assert kwargs["async_config"].run_async
        result = evaluate(**kwargs)
        result.test_results.reverse()
        return result

    monkeypatch.setattr(evaluate_dataframe, "evaluate", reverse_results)
    evaluate_dataframe.add_scores(frame)

    assert frame["exact_match"].tolist() == [1.0, 0.0]
    pd.testing.assert_frame_equal(frame.drop(columns=["exact_match"]), before)


def test_empty_frame_needs_no_evaluation():
    frame = pd.DataFrame(
        columns=["input", "actual_output", "expected_output", "context"]
    )
    evaluate_dataframe.add_scores(frame)
    assert frame["exact_match"].empty
