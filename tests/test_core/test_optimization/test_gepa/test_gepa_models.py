import pytest

from deepeval.dataset import Golden
from deepeval.metrics import BaseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms import GEPA
from deepeval.optimizer.configs import AsyncConfig, DisplayConfig
from deepeval.prompt import Prompt

DIAGNOSIS = "ScorerDiagnosisSchema"
REWRITE = "RewriterSchema"


class ScriptedLLM(DeepEvalBaseLLM):
    """Answers GEPA's two prompts and records which ones it was asked."""

    def __init__(self, name: str):
        self.name = name
        self.calls = []

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return self.name

    def generate(self, prompt, schema=None):
        self.calls.append(schema.__name__)
        if schema.__name__ == DIAGNOSIS:
            return schema(failures="terse", successes="none", analysis="terse")
        return schema(
            thought_process="add detail",
            revised_prompt=f"BETTER {self.name} {{input}}",
        )

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


class BetterMetric(BaseMetric):
    threshold = 0.5
    async_mode = False

    def measure(self, test_case, *args, **kwargs):
        self.score = 1.0 if "BETTER" in test_case.actual_output else 0.0
        self.reason = "scripted"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success


def _optimize(run_async: bool, **gepa_kwargs):
    optimizer_model = ScriptedLLM("optimizer")
    optimizer = PromptOptimizer(
        model_callback=lambda prompt, golden: prompt.interpolate(
            input=golden.input
        ),
        metrics=[BetterMetric()],
        optimizer_model=optimizer_model,
        algorithm=GEPA(
            iterations=1, pareto_size=1, random_seed=0, **gepa_kwargs
        ),
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(show_indicator=False),
    )
    best = optimizer.optimize(
        prompt=Prompt(text_template="Answer. {input}"),
        goldens=[Golden(input="a"), Golden(input="b")],
    )
    return best, optimizer_model


@pytest.mark.parametrize("run_async", [False, True])
def test_reflection_and_mutation_models_are_used(run_async):
    reflection = ScriptedLLM("reflection")
    mutation = ScriptedLLM("mutation")

    best, optimizer_model = _optimize(
        run_async, reflection_model=reflection, mutation_model=mutation
    )

    assert reflection.calls == [DIAGNOSIS]
    assert mutation.calls == [REWRITE]
    assert optimizer_model.calls == []
    assert best.text_template == "BETTER mutation {input}"


@pytest.mark.parametrize("run_async", [False, True])
def test_only_the_given_model_is_overridden(run_async):
    mutation = ScriptedLLM("mutation")

    _, optimizer_model = _optimize(run_async, mutation_model=mutation)

    assert optimizer_model.calls == [DIAGNOSIS]
    assert mutation.calls == [REWRITE]


@pytest.mark.parametrize("run_async", [False, True])
def test_models_default_to_optimizer_model(run_async):
    best, optimizer_model = _optimize(run_async)

    assert optimizer_model.calls == [DIAGNOSIS, REWRITE]
    assert best.text_template == "BETTER optimizer {input}"


def test_model_names_are_initialized(monkeypatch):
    built = {}

    def fake_initialize_model(model):
        built[model] = ScriptedLLM(model)
        return built[model], False

    monkeypatch.setattr(
        "deepeval.optimizer.algorithms.gepa.gepa.initialize_model",
        fake_initialize_model,
    )

    _optimize(False, reflection_model="small", mutation_model="large")

    assert built["small"].calls == [DIAGNOSIS]
    assert built["large"].calls == [REWRITE]
