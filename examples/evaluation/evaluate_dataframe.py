"""Write async evaluation scores back to the original pandas DataFrame.

Run `python examples/evaluation/evaluate_dataframe.py` with pandas installed.
The example uses ExactMatchMetric so it needs no model credentials.
"""

import pandas as pd

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import ExactMatchMetric
from deepeval.test_case import LLMTestCase


def add_scores(frame: pd.DataFrame) -> None:
    """Add an exact_match column in place without reading a results file."""
    cases = [
        LLMTestCase.model_validate(row)
        for row in frame.to_dict(orient="records")
    ]
    if not cases:
        frame["exact_match"] = []
        return

    result = evaluate(
        test_cases=cases,
        metrics=[ExactMatchMetric()],
        async_config=AsyncConfig(run_async=True),
        display_config=DisplayConfig(
            show_indicator=False, print_results=False, inspect_after_run=False
        ),
        cache_config=CacheConfig(write_cache=False),
    )

    # TestResult.index is the input position. DataFrame labels can repeat,
    # and async results can finish in a different order.
    scores = {}
    for test in result.test_results:
        if test.metrics_data:
            scores[test.index] = test.metrics_data[0].score
    frame["exact_match"] = [scores.get(i) for i in range(len(frame))]


if __name__ == "__main__":
    frame = pd.DataFrame(
        {
            "input": ["Capital of France?", "Capital of Spain?"],
            "actual_output": ["Paris", "Barcelona"],
            "expected_output": ["Paris", "Madrid"],
            "context": [
                ["Paris is the capital of France."],
                ["Madrid is the capital of Spain."],
            ],
        },
        index=[7, 7],
    )
    add_scores(frame)
    print(frame[["input", "exact_match"]])
