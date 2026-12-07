import asyncio
import time

import pytest

from deepeval.dataset import Golden
from deepeval.metrics import ExactMatchMetric
from deepeval.optimizer.algorithms import SIMBA
from deepeval.optimizer.algorithms.miprov2.bootstrapper import (
    DemonstrationBootstrapper,
)
from deepeval.optimizer.scorer import Scorer
from deepeval.optimizer.types import PromptConfiguration
from deepeval.prompt import Prompt
from tests.test_metrics.system_one_fakes import CannedLLM


class CallbackActivity:
    def __init__(self):
        self.active = 0
        self.peak = 0
        self.starts = []

    async def __call__(self, prompt, golden):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.starts.append(time.monotonic())
        try:
            await asyncio.sleep(0.005)
            return golden.expected_output
        finally:
            self.active -= 1


def scorer(activity, throttle=0):
    return Scorer(
        model_callback=activity,
        metrics=[ExactMatchMetric()],
        max_concurrent=1,
        throttle_seconds=throttle,
        optimizer_model=CannedLLM(),
    )


def goldens():
    return [Golden(input=f"q{i}", expected_output=f"a{i}") for i in range(4)]


@pytest.mark.asyncio
async def test_mipro_bootstrapping_obeys_scorer_concurrency():
    activity = CallbackActivity()
    bootstrapper = DemonstrationBootstrapper(
        scorer(activity),
        max_bootstrapped_demonstrations=4,
        max_labeled_demonstrations=0,
        num_demonstration_sets=1,
        random_state=0,
    )
    result = await bootstrapper.a_bootstrap(
        Prompt(text_template="Answer"), goldens()
    )
    assert any(group.demonstrations for group in result)
    assert activity.peak == 1
    assert activity.active == 0


@pytest.mark.asyncio
async def test_simba_trace_sampling_obeys_scorer_concurrency():
    activity = CallbackActivity()
    runner = SIMBA(
        iterations=1,
        minibatch_size=1,
        num_samples=4,
        num_candidates=1,
        minibatch_full_eval_steps=1,
        random_state=0,
    )
    runner.scorer = scorer(activity)
    runner.optimizer_model = CannedLLM()
    best, report = await runner.a_execute(
        Prompt(text_template="Answer"), goldens()
    )
    assert best.text_template == "Answer"
    assert report.best_id
    assert activity.peak == 1
    assert activity.active == 0


@pytest.mark.asyncio
async def test_throttle_delays_reusing_the_concurrency_slot():
    activity = CallbackActivity()
    configuration = PromptConfiguration.new(
        {"main": Prompt(text_template="Answer")}
    )
    assert (
        await scorer(activity, throttle=0.025).a_score_minibatch(
            configuration, goldens()[:2]
        )
        == 1
    )
    assert activity.starts[1] - activity.starts[0] >= 0.025
