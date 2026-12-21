import pandas as pd

from deepeval.benchmarks.ifeval.ifeval import IFEvalResult


def test_ifeval_result_accepts_the_predictions_frame():
    predictions = pd.DataFrame(
        [("Return JSON", "{}", True)],
        columns=["Input", "Prediction", "All_Instructions_Correct"],
    )

    result = IFEvalResult(
        overall_accuracy=0.5,
        instruction_breakdown={"detectable_format:json": 1.0},
        predictions=predictions,
    )

    assert result.predictions is predictions
