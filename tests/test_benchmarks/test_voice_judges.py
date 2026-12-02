"""VoiceJudges scoring on a tiny in-memory dataset with a fake decision model.
Offline: no dataset download, model or API key."""

import pytest

datasets = pytest.importorskip("datasets")

from deepeval.benchmarks import VoiceJudges
from deepeval.benchmarks.tasks import VoiceJudgesTask
from deepeval.errors import DeepEvalError
from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.models.system_one.schema import NoulAnswer, SystemOneAnswers


def _moment(moment_id, task, expected, **fields):
    return {
        "moment_id": moment_id,
        "call_id": "call-1",
        "task": task,
        "metric": fields.get("metric", "Audio Dropout"),
        "kind": "issue" if expected == "yes" else "lookalike",
        "strength": "strong" if expected == "yes" else None,
        "variant": "v",
        "caller_side": fields.get("caller_side", False),
        "question": f"Question {moment_id}?",
        "context": "A short clip from a phone call.",
        "channel": "agent",
        "expected": expected,
        "human_answer": fields.get(
            "human_answer", 1 if expected == "yes" else 3
        ),
        "truth_source": "human",
        "start_s": 1.0,
        "end_s": 2.0,
        "audio": {"bytes": f"RIFF-{moment_id}".encode(), "path": None},
    }


MOMENTS = [
    _moment("issue-heard", "audio_defects", "yes"),
    _moment("issue-missed", "audio_defects", "yes"),
    _moment("lookalike-dismissed", "audio_defects", "no"),
    _moment("fine", "audio_defects", "no", human_answer=2),
    _moment("caller", "prosody", "no", metric="Pauses", caller_side=True),
    _moment("broken", "prosody", "yes", metric="Pauses"),
]

PROBABILITIES = {
    b"RIFF-issue-heard": 0.9,
    b"RIFF-issue-missed": 0.2,
    b"RIFF-lookalike-dismissed": 0.1,
    b"RIFF-fine": 0.7,
    b"RIFF-caller": 0.3,
}


class _FakeDecisionModel(DeepEvalBaseAudioDecisionModel):
    def __init__(self):
        self.calls = []
        super().__init__("fake")

    def load_model(self):
        return None

    def get_model_name(self):
        return "fake"

    def decide(self, audio, questions, context=None):
        self.calls.append((audio, questions, context))
        if audio not in PROBABILITIES:
            raise DeepEvalError("no answer")
        (key,) = questions
        answers = SystemOneAnswers(
            nouls={key: NoulAnswer(probability=PROBABILITIES[audio])}
        )
        return answers, 0.01


def _benchmark(**kwargs):
    return VoiceJudges(dataset=datasets.Dataset.from_list(MOMENTS), **kwargs)


def test_scores_issues_caught_and_lookalikes_dismissed():
    model = _FakeDecisionModel()
    benchmark = _benchmark(max_concurrent=2)

    result = benchmark.evaluate(model=model)

    # Right: issue-heard, lookalike-dismissed, caller. Wrong: issue-missed,
    # fine (said yes) and broken (no answer).
    assert result.overall_accuracy == pytest.approx(3 / 6)
    assert result.issues_caught == pytest.approx(1 / 3)
    assert result.lookalikes_dismissed == pytest.approx(2 / 3)
    assert result.total_cost == pytest.approx(5 * 0.01)
    assert benchmark.overall_score == result.overall_accuracy

    tasks = benchmark.task_scores.set_index("Task")
    assert tasks.loc["audio_defects", "Score"] == pytest.approx(2 / 4)
    assert tasks.loc["prosody", "Score"] == pytest.approx(1 / 2)
    assert tasks.loc["prosody", "Moments"] == 2
    metrics = benchmark.metric_scores.set_index("Metric")
    assert metrics.loc["Pauses", "Look-alikes Dismissed"] == 1.0
    assert metrics.loc["Pauses", "Issues Caught"] == 0.0


def test_sends_the_clip_question_and_context_to_the_model():
    model = _FakeDecisionModel()
    _benchmark(tasks=[VoiceJudgesTask.AUDIO_DEFECTS]).evaluate(model=model)

    audio, questions, context = next(
        call for call in model.calls if call[0] == b"RIFF-issue-heard"
    )
    assert questions["event"].instructions == "Question issue-heard?"
    assert context == "A short clip from a phone call."


def test_yes_but_fine_counts_as_no_and_a_failed_call_as_wrong():
    benchmark = _benchmark()
    benchmark.evaluate(model=_FakeDecisionModel())

    predictions = benchmark.predictions.set_index("Moment ID")
    assert predictions.loc["fine", "Expected Output"] == "no"
    assert predictions.loc["fine", "Prediction"] == "yes"
    assert not predictions.loc["fine", "Correct"]
    assert predictions.loc["broken", "Prediction"] is None
    assert not predictions.loc["broken", "Correct"]
    assert predictions.loc["caller", "Caller Side"]


def test_task_filter_and_problems_per_task():
    model = _FakeDecisionModel()
    benchmark = _benchmark(
        tasks=[VoiceJudgesTask.AUDIO_DEFECTS], n_problems_per_task=2
    )

    benchmark.evaluate(model=model)

    assert list(benchmark.predictions["Moment ID"]) == [
        "issue-heard",
        "issue-missed",
    ]
    assert len(model.calls) == 2


def test_probability_at_the_cutoff_is_a_yes():
    benchmark = _benchmark()
    golden = benchmark.load_benchmark_dataset(VoiceJudgesTask.AUDIO_DEFECTS)[0]

    class _Halfway(_FakeDecisionModel):
        def decide(self, audio, questions, context=None):
            (key,) = questions
            return (
                SystemOneAnswers(nouls={key: NoulAnswer(probability=0.5)}),
                None,
            )

    result = benchmark.predict(_Halfway(), golden)
    assert result["prediction"] == "yes"
    assert result["cost"] == 0.0
    assert golden.additional_metadata["audio"] == b"RIFF-issue-heard"
