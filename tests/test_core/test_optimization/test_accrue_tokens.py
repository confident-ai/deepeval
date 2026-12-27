import pytest

from deepeval.dataset.golden import Golden
from deepeval.metrics import BaseMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.models.utils import EvaluationCost
from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms import GEPA
from deepeval.optimizer.algorithms.copro.proposer import COPROProposer
from deepeval.optimizer.algorithms.copro.schema import (
    COPROProposalSchema,
    GuidelineListSchema,
)
from deepeval.optimizer.algorithms.miprov2.proposer.proposer import (
    InstructionProposer,
)
from deepeval.optimizer.algorithms.miprov2.proposer.schema import (
    DatasetSummarySchema,
    InstructionProposalSchema,
)
from deepeval.optimizer.algorithms.simba.proposer import SIMBAProposer
from deepeval.optimizer.algorithms.simba.schema import SIMBARewriteSchema
from deepeval.optimizer.configs import AsyncConfig, DisplayConfig
from deepeval.optimizer.rewriter import Rewriter
from deepeval.optimizer.rewriter.schema import RewriterSchema
from deepeval.optimizer.scorer import Scorer
from deepeval.optimizer.scorer.schema import (
    ScorerDiagnosisResult,
    ScorerDiagnosisSchema,
)
from deepeval.optimizer.types import PromptConfiguration
from deepeval.prompt.prompt import Prompt


class _StubMetric(BaseMetric):
    def __init__(self) -> None:
        self.threshold = 0.5

    def measure(
        self,
        test_case,
        _show_indicator: bool = False,
        _in_component: bool = False,
    ) -> float:
        self.score = (
            1.0 if "improved" in (test_case.actual_output or "") else 0.0
        )
        self.reason = "needs improvement" if self.score < 1.0 else "good"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(
        self,
        test_case,
        _show_indicator: bool = False,
        _in_component: bool = False,
    ) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


class _EvaluationCostModel(DeepEvalBaseLLM):
    def __init__(self) -> None:
        super().__init__("fake-cost-model")

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return "fake-cost-model"

    def generate(self, prompt: str, schema=None):
        cost = EvaluationCost(0.001, input_tokens=10, output_tokens=5)
        if schema is ScorerDiagnosisSchema:
            return schema(failures="f", successes="s", analysis="a"), cost
        if schema is RewriterSchema:
            return (
                schema(thought_process="t", revised_prompt="improved {input}"),
                cost,
            )
        if schema is GuidelineListSchema:
            return schema(guidelines=["be clearer"]), cost
        if schema is COPROProposalSchema:
            return (
                schema(thought_process="t", revised_prompt="improved {input}"),
                cost,
            )
        if schema is DatasetSummarySchema:
            return schema(summary="short qa"), cost
        if schema is InstructionProposalSchema:
            return (
                schema(
                    thought_process="t", revised_instruction="improved {input}"
                ),
                cost,
            )
        if schema is SIMBARewriteSchema:
            return (
                schema(discussion="d", revised_prompt="improved {input}"),
                cost,
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema=schema)


def _prompt_and_goldens():
    prompt = Prompt(text_template="base {input}")
    goldens = [
        Golden(input="q1", expected_output="a1"),
        Golden(input="q2", expected_output="a2"),
    ]
    return prompt, goldens


@pytest.mark.parametrize("using_native", [False, True])
def test_scorer_handles_evaluation_cost(using_native: bool) -> None:
    prompt, goldens = _prompt_and_goldens()
    scorer = Scorer(
        model_callback=lambda p, g: "bad",
        metrics=[_StubMetric()],
        max_concurrent=1,
        throttle_seconds=0.0,
        optimizer_model=_EvaluationCostModel(),
    )
    scorer.using_native_model = using_native
    cfg = PromptConfiguration.new(prompts={"__module__": prompt})

    result = scorer.get_minibatch_feedback(cfg, "__module__", goldens[:1])
    assert result.analysis == "a"


@pytest.mark.asyncio
async def test_scorer_async_handles_evaluation_cost() -> None:
    prompt, goldens = _prompt_and_goldens()
    scorer = Scorer(
        model_callback=lambda p, g: "bad",
        metrics=[_StubMetric()],
        max_concurrent=1,
        throttle_seconds=0.0,
        optimizer_model=_EvaluationCostModel(),
    )
    scorer.using_native_model = True
    cfg = PromptConfiguration.new(prompts={"__module__": prompt})

    result = await scorer.a_get_minibatch_feedback(
        cfg, "__module__", goldens[:1]
    )
    assert result.analysis == "a"


@pytest.mark.parametrize("using_native", [False, True])
def test_rewriter_handles_evaluation_cost(using_native: bool) -> None:
    prompt, _ = _prompt_and_goldens()
    rewriter = Rewriter(optimizer_model=_EvaluationCostModel())
    rewriter.using_native_model = using_native
    diagnosis = ScorerDiagnosisResult(
        failures="f", successes="s", analysis="a", results=["r"]
    )

    revised = rewriter.rewrite(prompt, diagnosis)
    assert revised.text_template == "improved {input}"


@pytest.mark.asyncio
async def test_rewriter_async_handles_evaluation_cost() -> None:
    prompt, _ = _prompt_and_goldens()
    rewriter = Rewriter(optimizer_model=_EvaluationCostModel())
    rewriter.using_native_model = True
    diagnosis = ScorerDiagnosisResult(
        failures="f", successes="s", analysis="a", results=["r"]
    )

    revised = await rewriter.a_rewrite(prompt, diagnosis)
    assert revised.text_template == "improved {input}"


def test_copro_proposer_handles_evaluation_cost() -> None:
    prompt, _ = _prompt_and_goldens()
    proposer = COPROProposer(optimizer_model=_EvaluationCostModel())
    proposer.using_native_model = True

    candidates = proposer.propose_bootstrap(prompt, breadth=1)
    assert [c.text_template for c in candidates] == ["improved {input}"]


@pytest.mark.asyncio
async def test_copro_proposer_async_handles_evaluation_cost() -> None:
    prompt, _ = _prompt_and_goldens()
    proposer = COPROProposer(optimizer_model=_EvaluationCostModel())
    proposer.using_native_model = True

    candidates = await proposer.a_propose_bootstrap(prompt, breadth=1)
    assert [c.text_template for c in candidates] == ["improved {input}"]


def test_miprov2_proposer_handles_evaluation_cost() -> None:
    prompt, goldens = _prompt_and_goldens()
    proposer = InstructionProposer(optimizer_model=_EvaluationCostModel())
    proposer.using_native_model = True

    candidates = proposer.propose(prompt, goldens[:1], num_candidates=2)
    assert any(c.text_template == "improved {input}" for c in candidates)


@pytest.mark.asyncio
async def test_miprov2_proposer_async_handles_evaluation_cost() -> None:
    prompt, goldens = _prompt_and_goldens()
    proposer = InstructionProposer(optimizer_model=_EvaluationCostModel())
    proposer.using_native_model = True

    candidates = await proposer.a_propose(prompt, goldens[:1], num_candidates=2)
    assert any(c.text_template == "improved {input}" for c in candidates)


def test_simba_proposer_handles_evaluation_cost() -> None:
    prompt, _ = _prompt_and_goldens()
    proposer = SIMBAProposer(optimizer_model=_EvaluationCostModel())
    proposer.using_native_model = True

    revised = proposer.rewrite_from_introspection(
        prompt, "i", "good", 1.0, "ok", "i", "bad", 0.0, "bad"
    )
    assert revised.text_template == "improved {input}"


@pytest.mark.asyncio
async def test_simba_proposer_async_handles_evaluation_cost() -> None:
    prompt, _ = _prompt_and_goldens()
    proposer = SIMBAProposer(optimizer_model=_EvaluationCostModel())
    proposer.using_native_model = True

    revised = await proposer.a_rewrite_from_introspection(
        prompt, "i", "good", 1.0, "ok", "i", "bad", 0.0, "bad"
    )
    assert revised.text_template == "improved {input}"


def test_gepa_optimize_handles_evaluation_cost() -> None:
    prompt, goldens = _prompt_and_goldens()
    optimizer = PromptOptimizer(
        model_callback=lambda p, g: (
            "improved answer" if "improved" in p.text_template else "bad"
        ),
        metrics=[_StubMetric()],
        optimizer_model=_EvaluationCostModel(),
        algorithm=GEPA(
            iterations=1,
            minibatch_size=1,
            pareto_size=1,
            random_seed=0,
            reflection_model=None,
            mutation_model=None,
        ),
        async_config=AsyncConfig(run_async=False),
        display_config=DisplayConfig(show_indicator=False),
    )

    best = optimizer.optimize(prompt, goldens)
    assert best.text_template == "improved {input}"
