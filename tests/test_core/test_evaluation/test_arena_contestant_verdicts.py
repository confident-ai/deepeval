import json

import pytest

from deepeval.evaluate.compare import update_test_run_map
from deepeval.evaluate.utils import create_arena_metric_data
from deepeval.metrics import ArenaGEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import (
    ArenaTestCase,
    Contestant,
    LLMTestCase,
    SingleTurnParams,
)
from deepeval.test_run.test_run import MetricScores, TestRun as ArenaRun


class ContentJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt, schema=None, **kwargs):
        if schema.__name__ == "RewrittenReason":
            return schema(rewritten_reason="The complete answer won.")
        decoder = json.JSONDecoder()
        for start, char in enumerate(prompt):
            if char != "{":
                continue
            try:
                data, _ = decoder.raw_decode(prompt[start:])
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict) or "arena_test_cases" not in data:
                continue
            for name, candidate in data["arena_test_cases"].items():
                if json.loads(candidate)["actual_output"] == "Complete answer":
                    return schema(winner=name, reason="The answer is complete.")
        raise AssertionError("No complete answer in the arena prompt")

    async def a_generate(self, prompt, schema=None, **kwargs):
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self):
        return "content-judge"


def make_metric(async_mode):
    return ArenaGEval(
        name="Completeness",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=["Choose the complete answer."],
        model=ContentJudge(),
        async_mode=async_mode,
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("winner_index", [0, 1, 2])
def test_contestant_results_agree_with_win_counts(async_mode, winner_index):
    case = ArenaTestCase(
        contestants=[
            Contestant(
                name=f"model-{index}",
                test_case=LLMTestCase(
                    input="Give a complete answer.",
                    actual_output=(
                        "Complete answer"
                        if index == winner_index
                        else "Partial"
                    ),
                ),
            )
            for index in range(3)
        ]
    )
    metric = make_metric(async_mode)
    winner = metric.measure(case, _show_indicator=False)
    assert winner == f"model-{winner_index}"
    assert metric.is_successful() is True
    runs = {
        contestant.name: ArenaRun(
            metricsScores=[
                MetricScores(
                    metric=metric.name, scores=[], passes=0, fails=0, errors=0
                )
            ]
        )
        for contestant in case.contestants
    }
    update_test_run_map(case, 0, runs, metric, winner, 0.1)

    for name, run in runs.items():
        won = name == winner
        restored = ArenaRun.model_validate_json(
            run.model_dump_json(by_alias=True)
        )
        result = restored.test_cases[0]
        row = result.metrics_data[0]
        assert row.score == int(won)
        assert row.threshold == 1
        assert row.success is won
        assert result.success is won
        assert restored.test_passed == int(won)
        assert restored.test_failed == int(not won)
        assert restored.metrics_scores[0].passes == int(won)
        assert restored.metrics_scores[0].fails == int(not won)
    assert metric.is_successful() is True


@pytest.mark.parametrize("contestant", ["model-0", "model-1"])
def test_error_rows_remain_failed_without_a_score(contestant):
    metric = make_metric(False)
    metric.error = "Judge unavailable"
    row = create_arena_metric_data(metric, contestant)
    assert row.success is False
    assert row.score is None
    assert row.error == "Judge unavailable"
