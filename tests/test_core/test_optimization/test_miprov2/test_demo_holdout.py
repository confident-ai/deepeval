from types import SimpleNamespace

import pytest

from deepeval.dataset.golden import ConversationalGolden, Golden
from deepeval.optimizer.algorithms.miprov2 import miprov2 as miprov2_module
from deepeval.optimizer.algorithms.miprov2.bootstrapper import (
    Demonstration,
    DemonstrationSet,
)
from deepeval.optimizer.algorithms.miprov2.miprov2 import MIPROV2
from deepeval.prompt.prompt import Prompt
from deepeval.test_case import Turn


class _Study:
    """Always picks the first instruction and the first demo set."""

    def __init__(self):
        self.best_trial = SimpleNamespace(params={})
        self.best_trial.suggest_categorical = self._suggest

    def _suggest(self, name, choices):
        self.best_trial.params[name] = choices[0]
        return choices[0]

    def ask(self):
        return self.best_trial

    def tell(self, trial, score):
        self.told = score


class _CopyingScorer:
    """Scores 1.0 only when the golden's own answer is in the prompt."""

    def __init__(self):
        self.prompts = []

    def score_pareto(self, prompt_configuration, goldens):
        text = prompt_configuration.prompts["__module__"].text_template
        self.prompts.extend(text for _ in goldens)
        return [float(_answer(golden) in text) for golden in goldens]

    def score_minibatch(self, prompt_configuration, minibatch):
        scores = self.score_pareto(prompt_configuration, minibatch)
        return sum(scores) / len(scores)

    async def a_score_pareto(self, prompt_configuration, goldens):
        return self.score_pareto(prompt_configuration, goldens)

    async def a_score_minibatch(self, prompt_configuration, minibatch):
        return self.score_minibatch(prompt_configuration, minibatch)


def _answer(golden):
    if isinstance(golden, Golden):
        return golden.expected_output
    return golden.expected_outcome


def _golden(i, conversational):
    if conversational:
        return ConversationalGolden(
            scenario="s",
            expected_outcome=f"a{i}",
            turns=[Turn(role="user", content=f"q{i}")],
        )
    return Golden(input=f"q{i}", expected_output=f"a{i}")


@pytest.mark.asyncio
@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize("conversational", [False, True])
async def test_golden_is_not_scored_with_its_own_demo(
    monkeypatch, run_async, conversational
):
    prompt = Prompt(text_template="base {input}")
    demo_set = DemonstrationSet(
        demonstrations=[
            Demonstration(input_text=f"q{i}", output_text=f"a{i}")
            for i in range(2)
        ]
    )
    # The first two goldens are demos, the third is not.
    goldens = [_golden(i, conversational) for i in range(3)]

    async def a_propose(*args):
        return [prompt]

    async def a_bootstrap(*args):
        return [demo_set]

    study = _Study()
    monkeypatch.setattr(miprov2_module, "OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(miprov2_module, "TPESampler", lambda seed: None)
    monkeypatch.setattr(
        miprov2_module,
        "optuna",
        SimpleNamespace(
            create_study=lambda **kwargs: study,
            logging=SimpleNamespace(WARNING=0, set_verbosity=lambda *_: None),
        ),
    )
    algo = MIPROV2(num_trials=1, num_candidates=1)
    algo.scorer = _CopyingScorer()
    algo.proposer = SimpleNamespace(
        propose=lambda *args: [prompt], a_propose=a_propose
    )
    algo.bootstrapper = SimpleNamespace(
        bootstrap=lambda *args: [demo_set], a_bootstrap=a_bootstrap
    )
    monkeypatch.setattr(algo, "_init_components", lambda: None)

    if run_async:
        best_prompt, report = await algo.a_execute(prompt, goldens)
    else:
        best_prompt, report = algo.execute(prompt, goldens)

    # Both the minibatch score and the reported score are free of copying.
    assert study.told == 0.0
    assert report.pareto_scores[report.best_id] == [0.0, 0.0, 0.0]

    # Only the golden's own demo is left out, and only while scoring.
    first, second, third = algo.scorer.prompts[-3:]
    assert "a0" not in first and "a1" in first
    assert "a1" not in second and "a0" in second
    assert third == best_prompt.text_template
    assert "a0" in third and "a1" in third
