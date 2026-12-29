import pytest

from deepeval.benchmarks import BigBenchHard
from deepeval.benchmarks.tasks import BigBenchHardTask
from deepeval.dataset import Golden
from deepeval.scorer import Scorer


class _FreeTextModel:
    def __init__(self, responses):
        self.responses = responses

    def batch_generate(self, prompts):
        assert len(prompts) == len(self.responses)
        return self.responses


def _benchmark(enable_cot):
    # Avoid loading a dataset for these local examples.
    bench = BigBenchHard.__new__(BigBenchHard)
    bench.n_shots = 0
    bench.enable_cot = enable_cot
    bench.scorer = Scorer()
    return bench


@pytest.mark.parametrize(
    "task,answer",
    [
        (BigBenchHardTask.WORD_SORTING, "costume counterpart oven"),
        (BigBenchHardTask.DYCK_LANGUAGES, "} ] >"),
    ],
)
@pytest.mark.parametrize("enable_cot", [True, False])
def test_free_text_batch_preserves_the_whole_sequence(task, answer, enable_cot):
    golden = Golden(input="example", expected_output=answer)
    wrong = "extra " + answer
    model = _FreeTextModel([answer, wrong])
    bench = _benchmark(enable_cot)
    results = bench.batch_predict(model, task, [golden, golden])

    assert results == [
        {"prediction": answer, "score": 1},
        {"prediction": wrong, "score": 0},
    ]


@pytest.mark.parametrize(
    "task,answer",
    [
        (BigBenchHardTask.WORD_SORTING, "ant bee"),
        (BigBenchHardTask.DYCK_LANGUAGES, "] )"),
    ],
)
def test_sequence_after_chain_of_thought(task, answer):
    golden = Golden(input="example", expected_output=answer)
    model = _FreeTextModel([f"Reasoning. So the answer is {answer}."])
    result = _benchmark(True).batch_predict(model, task, [golden])

    assert result == [{"prediction": answer, "score": 1}]


def test_single_closer_is_not_punctuation():
    golden = Golden(input="(", expected_output=")")
    model = _FreeTextModel([")"])
    result = _benchmark(True).batch_predict(
        model, BigBenchHardTask.DYCK_LANGUAGES, [golden]
    )

    assert result == [{"prediction": ")", "score": 1}]
