from deepeval.benchmarks.ifeval.ifeval import IFEvalResult


def test_ifeval_result_accepts_the_predictions_frame():
    predictions = object()

    result = IFEvalResult(
        overall_accuracy=0.5,
        instruction_breakdown={"detectable_format:json": 1.0},
        predictions=predictions,
    )

    assert result.predictions is predictions
