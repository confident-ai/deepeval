import pytest

from deepeval.dataset import Golden
from deepeval.metrics import ExactMatchMetric
from deepeval.optimizer.algorithms.miprov2.bootstrapper import (
    DemonstrationBootstrapper,
)
from deepeval.optimizer.scorer import Scorer
from deepeval.prompt import Prompt
from tests.test_metrics.system_one_fakes import CannedLLM


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("bootstrapped_limit", [0, 1])
async def test_labeled_examples_have_their_own_sampling_budget(
    asynchronous, bootstrapped_limit
):
    generated = []

    def generate(prompt, golden):
        generated.append(golden.input)
        return golden.expected_output

    scorer = Scorer(
        model_callback=generate,
        metrics=[ExactMatchMetric()],
        max_concurrent=1,
        throttle_seconds=0,
        optimizer_model=CannedLLM(),
    )
    bootstrapper = DemonstrationBootstrapper(
        scorer=scorer,
        max_bootstrapped_demonstrations=bootstrapped_limit,
        max_labeled_demonstrations=4,
        num_demonstration_sets=1,
        random_state=4,
    )
    goldens = [Golden(input=f"q{i}", expected_output=f"a{i}") for i in range(5)]
    prompt = Prompt(text_template="Answer {input}")
    if asynchronous:
        sets = await bootstrapper.a_bootstrap(prompt, goldens)
    else:
        sets = bootstrapper.bootstrap(prompt, goldens)

    populated = [group for group in sets if group.demonstrations]
    assert len(populated) == 1
    assert len(populated[0].demonstrations) == 4
    assert len({demo.golden_index for demo in populated[0].demonstrations}) == 4
    assert len(generated) <= bootstrapped_limit
    assert all(
        demo.output_text == goldens[demo.golden_index].expected_output
        for demo in populated[0].demonstrations
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("num_sets", [1, 5])
async def test_labeled_pool_does_not_increase_failed_generation_attempts(
    asynchronous, num_sets
):
    generated = []

    def generate(prompt, golden):
        generated.append(golden.input)
        return "incorrect output"

    scorer = Scorer(
        model_callback=generate,
        metrics=[ExactMatchMetric()],
        max_concurrent=1,
        throttle_seconds=0,
        optimizer_model=CannedLLM(),
    )
    bootstrapper = DemonstrationBootstrapper(
        scorer=scorer,
        max_bootstrapped_demonstrations=1,
        max_labeled_demonstrations=100,
        num_demonstration_sets=num_sets,
        random_state=4,
    )
    goldens = [
        Golden(input=f"q{i}", expected_output=f"a{i}") for i in range(100)
    ]
    prompt = Prompt(text_template="Answer {input}")
    if asynchronous:
        sets = await bootstrapper.a_bootstrap(prompt, goldens)
    else:
        sets = bootstrapper.bootstrap(prompt, goldens)

    assert len(generated) == (min(num_sets, 3) if asynchronous else 3)
    populated = [group for group in sets if group.demonstrations]
    assert len(populated) == num_sets
    assert all(len(group.demonstrations) == 100 for group in populated)
    assert all(
        demo.output_text == goldens[demo.golden_index].expected_output
        for group in populated
        for demo in group.demonstrations
    )
