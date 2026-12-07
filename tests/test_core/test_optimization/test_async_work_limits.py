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
    bounded_scorer = scorer(activity)
    bootstrapper = DemonstrationBootstrapper(
        bounded_scorer,
        max_bootstrapped_demonstrations=4,
        max_labeled_demonstrations=0,
        num_demonstration_sets=1,
        random_state=0,
    )
    prompt = Prompt(text_template="Answer")
    result = await asyncio.wait_for(
        bootstrapper.a_bootstrap(prompt, goldens()), timeout=2
    )
    assert any(group.demonstrations for group in result)
    assert await asyncio.wait_for(
        bounded_scorer.a_score_pareto(
            PromptConfiguration.new({"main": prompt}), goldens()
        ),
        timeout=2,
    ) == [1.0] * len(goldens())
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
@pytest.mark.parametrize("seed,strategy", [(1, "rule"), (0, "demo")])
async def test_simba_single_slot_reaches_candidate_and_full_scoring(
    seed, strategy
):
    calls = []

    async def callback(prompt, golden):
        calls.append((prompt.text_template, golden.input))
        await asyncio.sleep(0.001)
        return (
            "incorrect"
            if prompt.text_template == "Answer"
            else golden.expected_output
        )

    model = CannedLLM(reply='{"revised_prompt": "Improved answer"}')
    runner = SIMBA(
        iterations=1,
        minibatch_size=1,
        num_samples=2,
        num_candidates=1,
        minibatch_full_eval_steps=1,
        random_state=seed,
    )
    runner.scorer = Scorer(
        model_callback=callback,
        metrics=[ExactMatchMetric()],
        max_concurrent=1,
        throttle_seconds=0.001,
        optimizer_model=model,
    )
    runner.optimizer_model = model
    cases = goldens()[:3]
    best, report = await asyncio.wait_for(
        runner.a_execute(Prompt(text_template="Answer"), cases), timeout=2
    )

    assert best.text_template != "Answer"
    assert bool(model.prompts) is (strategy == "rule")
    assert len(calls) == 2 + 1 + len(cases)
    assert [prompt for prompt, _ in calls[:2]] == ["Answer", "Answer"]
    assert all(prompt == best.text_template for prompt, _ in calls[2:])
    assert report.pareto_scores[report.best_id] == [1.0] * len(cases)
    assert len(report.accepted_iterations) == 1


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


@pytest.mark.asyncio
async def test_simba_proposals_share_the_concurrency_bound():
    class DelayedOptimizer(CannedLLM):
        def __init__(self):
            super().__init__(reply='{"revised_prompt": "Improved answer"}')
            self.active = 0
            self.peak = 0

        async def a_generate(self, prompt, schema=None, **kwargs):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.01)
                return self.generate(prompt, schema=schema, **kwargs)
            finally:
                self.active -= 1

    async def callback(prompt, golden):
        return (
            "incorrect"
            if prompt.text_template == "Answer"
            else golden.expected_output
        )

    model = DelayedOptimizer()
    runner = SIMBA(
        iterations=1,
        minibatch_size=4,
        num_samples=2,
        num_candidates=4,
        minibatch_full_eval_steps=1,
        random_state=1,
    )
    runner.scorer = Scorer(
        model_callback=callback,
        metrics=[ExactMatchMetric()],
        max_concurrent=1,
        throttle_seconds=0,
        optimizer_model=model,
    )
    runner.optimizer_model = model
    best, report = await asyncio.wait_for(
        runner.a_execute(Prompt(text_template="Answer"), goldens()), timeout=2
    )
    assert len(model.prompts) >= 2
    assert model.peak == 1
    assert model.active == 0
    assert best.text_template != "Answer"
    assert report.pareto_scores[report.best_id] == [1.0] * len(goldens())
