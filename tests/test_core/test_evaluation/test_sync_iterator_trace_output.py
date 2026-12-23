import pytest

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import BaseMetric
from deepeval.tracing import observe, update_current_trace


class RecordActualOutput(BaseMetric):
    def __init__(self):
        self.threshold = 0.5
        self.async_mode = False
        self.seen = []

    def measure(self, test_case, *args, **kwargs):
        self.seen.append(test_case.actual_output)
        self.score, self.success = 1.0, True
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.success

    @property
    def __name__(self):
        return "Record Actual Output"


@observe()
def answer(question):
    return "five"


@observe()
def retrieve(question):
    return ["doc"]


@observe()
def answer_and_set_trace_output(question):
    update_current_trace(output="set by the app")
    return "five"


@pytest.mark.parametrize(
    "app, golden_output, expected",
    [
        (answer, None, "five"),
        (answer, "stale", "five"),
        (answer_and_set_trace_output, None, "set by the app"),
    ],
)
def test_sync_evals_iterator_scores_the_output_of_the_app(
    app, golden_output, expected
):
    metric = RecordActualOutput()
    dataset = EvaluationDataset(
        goldens=[Golden(input="2 + 3", actual_output=golden_output)]
    )

    for golden in dataset.evals_iterator(
        metrics=[metric], async_config=AsyncConfig(run_async=False)
    ):
        app(golden.input)

    assert metric.seen == [expected]


def test_sync_evals_iterator_keeps_an_assigned_output_after_two_calls():
    metric = RecordActualOutput()
    dataset = EvaluationDataset(goldens=[Golden(input="2 + 3")])

    for golden in dataset.evals_iterator(
        metrics=[metric], async_config=AsyncConfig(run_async=False)
    ):
        retrieve(golden.input)
        golden.actual_output = answer(golden.input)

    assert metric.seen == ["five"]
