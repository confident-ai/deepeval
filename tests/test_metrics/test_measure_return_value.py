import os
from typing import Any, Dict, Type

import pytest
from pydantic import BaseModel

from deepeval.metrics import (
    GoalAccuracyMetric,
    ImageCoherenceMetric,
    ImageEditingMetric,
    ImageHelpfulnessMetric,
    ImageReferenceMetric,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TextToImageMetric,
    ToolUseMetric,
    TopicAdherenceMetric,
)
from deepeval.metrics.goal_accuracy.schema import GoalScore, PlanScore
from deepeval.metrics.multimodal_metrics.image_coherence.schema import (
    ReasonScore as ImageCoherenceReasonScore,
)
from deepeval.metrics.multimodal_metrics.image_editing.schema import (
    ReasonScore as ImageEditingReasonScore,
)
from deepeval.metrics.multimodal_metrics.image_helpfulness.schema import (
    ReasonScore as ImageHelpfulnessReasonScore,
)
from deepeval.metrics.multimodal_metrics.image_reference.schema import (
    ReasonScore as ImageReferenceReasonScore,
)
from deepeval.metrics.multimodal_metrics.text_to_image.schema import (
    ReasonScore as TextToImageReasonScore,
)
from deepeval.metrics.plan_adherence.schema import (
    AgentPlan as PlanAdherenceAgentPlan,
    PlanAdherenceScore,
)
from deepeval.metrics.plan_quality.schema import (
    AgentPlan as PlanQualityAgentPlan,
    PlanQualityScore,
)
from deepeval.metrics.step_efficiency.schema import EfficiencyVerdict, Task
from deepeval.metrics.tool_use.schema import (
    ArgumentCorrectnessScore,
    Reason as ToolUseReason,
    ToolSelectionScore as ToolUseSelectionScore,
)
from deepeval.metrics.topic_adherence.schema import (
    QAPair,
    QAPairs,
    RelevancyVerdict,
    TopicAdherenceReason,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MLLMImage,
    ToolCall,
    Turn,
)

CAR_IMAGE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "images", "car.png"
)


class StubJudgeModel(DeepEvalBaseLLM):
    def __init__(self, responses: Dict[Type[BaseModel], BaseModel]):
        self._responses = responses
        super().__init__(model="stub-judge")

    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return "stub-judge"

    def supports_multimodal(self) -> bool:
        return True

    def generate(self, prompt: Any, schema: Type[BaseModel] = None):
        if schema is None:
            return "stub reason"
        return self._responses[schema]

    async def a_generate(self, prompt: Any, schema: Type[BaseModel] = None):
        return self.generate(prompt, schema=schema)


def _make_stub_model() -> StubJudgeModel:
    return StubJudgeModel(
        {
            GoalScore: GoalScore(score=0.8, reason="Goal achieved"),
            PlanScore: PlanScore(score=0.6, reason="Reasonable plan"),
            Task: Task(task="Book a flight"),
            PlanAdherenceAgentPlan: PlanAdherenceAgentPlan(
                plan=["Search flights", "Book flight"]
            ),
            PlanAdherenceScore: PlanAdherenceScore(
                score=0.75, reason="Followed the plan"
            ),
            PlanQualityAgentPlan: PlanQualityAgentPlan(
                plan=["Search flights", "Book flight"]
            ),
            PlanQualityScore: PlanQualityScore(score=0.85, reason="Clear plan"),
            EfficiencyVerdict: EfficiencyVerdict(
                score=0.9, reason="Efficient execution"
            ),
            ToolUseSelectionScore: ToolUseSelectionScore(
                score=0.8, reason="Good tool choice"
            ),
            ArgumentCorrectnessScore: ArgumentCorrectnessScore(
                score=0.9, reason="Valid arguments"
            ),
            ToolUseReason: ToolUseReason(reason="Tools used properly"),
            QAPairs: QAPairs(
                qa_pairs=[
                    QAPair(
                        question="Can I get a refund?",
                        response="Yes, within 30 days.",
                    )
                ]
            ),
            RelevancyVerdict: RelevancyVerdict(verdict="TP", reason="On topic"),
            TopicAdherenceReason: TopicAdherenceReason(
                reason="Stayed on topic"
            ),
            ImageCoherenceReasonScore: ImageCoherenceReasonScore(
                score=8.0, reasoning="Coherent with context"
            ),
            ImageHelpfulnessReasonScore: ImageHelpfulnessReasonScore(
                score=7.0, reasoning="Helpful image"
            ),
            ImageReferenceReasonScore: ImageReferenceReasonScore(
                score=9.0, reasoning="Accurate reference"
            ),
            ImageEditingReasonScore: ImageEditingReasonScore(
                score=[8.0, 9.0], reasoning="Edited cleanly"
            ),
            TextToImageReasonScore: TextToImageReasonScore(
                score=[8.0, 9.0], reasoning="Matches prompt"
            ),
        }
    )


def _trace_test_case() -> LLMTestCase:
    test_case = LLMTestCase(
        input="Book a flight",
        actual_output="Booked your flight.",
    )
    test_case._trace_dict = {
        "name": "flight_agent",
        "input": "Book a flight",
        "output": "Booked your flight.",
    }
    return test_case


def _metric_cases():
    image = MLLMImage(url=CAR_IMAGE)
    return [
        pytest.param(
            lambda model, async_mode: GoalAccuracyMetric(
                model=model,
                eval_mode="llm",
                async_mode=async_mode,
            ),
            lambda: ConversationalTestCase(
                turns=[
                    Turn(role="user", content="Book a flight"),
                    Turn(role="assistant", content="Booked your flight."),
                ]
            ),
            id="goal_accuracy",
        ),
        pytest.param(
            lambda model, async_mode: PlanAdherenceMetric(
                model=model,
                eval_mode="llm",
                async_mode=async_mode,
            ),
            _trace_test_case,
            id="plan_adherence",
        ),
        pytest.param(
            lambda model, async_mode: PlanQualityMetric(
                model=model,
                eval_mode="llm",
                async_mode=async_mode,
            ),
            _trace_test_case,
            id="plan_quality",
        ),
        pytest.param(
            lambda model, async_mode: StepEfficiencyMetric(
                model=model,
                eval_mode="llm",
                async_mode=async_mode,
            ),
            _trace_test_case,
            id="step_efficiency",
        ),
        pytest.param(
            lambda model, async_mode: ToolUseMetric(
                available_tools=[ToolCall(name="search")],
                model=model,
                eval_mode="llm",
                async_mode=async_mode,
            ),
            lambda: ConversationalTestCase(
                turns=[
                    Turn(role="user", content="Search docs"),
                    Turn(
                        role="assistant",
                        content="Found docs.",
                        tools_called=[ToolCall(name="search")],
                    ),
                ]
            ),
            id="tool_use",
        ),
        pytest.param(
            lambda model, async_mode: TopicAdherenceMetric(
                relevant_topics=["refunds"],
                model=model,
                eval_mode="llm",
                async_mode=async_mode,
            ),
            lambda: ConversationalTestCase(
                turns=[
                    Turn(role="user", content="Can I get a refund?"),
                    Turn(role="assistant", content="Yes, within 30 days."),
                ]
            ),
            id="topic_adherence",
        ),
        pytest.param(
            lambda model, async_mode: ImageCoherenceMetric(
                model=model,
                async_mode=async_mode,
            ),
            lambda: LLMTestCase(
                input="Show a car",
                actual_output=f"Here is a car {image}.",
            ),
            id="image_coherence",
        ),
        pytest.param(
            lambda model, async_mode: ImageHelpfulnessMetric(
                model=model,
                async_mode=async_mode,
            ),
            lambda: LLMTestCase(
                input="Show a car",
                actual_output=f"Here is a car {image}.",
            ),
            id="image_helpfulness",
        ),
        pytest.param(
            lambda model, async_mode: ImageReferenceMetric(
                model=model,
                async_mode=async_mode,
            ),
            lambda: LLMTestCase(
                input="Show a car",
                actual_output=f"Here is a car {image}.",
            ),
            id="image_reference",
        ),
        pytest.param(
            lambda model, async_mode: ImageEditingMetric(
                model=model,
                async_mode=async_mode,
            ),
            lambda: LLMTestCase(
                input=f"Make this car red {image}",
                actual_output=f"Edited car {image}",
            ),
            id="image_editing",
        ),
        pytest.param(
            lambda model, async_mode: TextToImageMetric(
                model=model,
                async_mode=async_mode,
            ),
            lambda: LLMTestCase(
                input="Draw a red car",
                actual_output=f"Generated car {image}",
            ),
            id="text_to_image",
        ),
    ]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("build_metric, build_test_case", _metric_cases())
def test_measure_returns_score_in_sync_and_async_modes(
    build_metric, build_test_case, async_mode
):
    metric = build_metric(_make_stub_model(), async_mode)
    test_case = build_test_case()

    returned_score = metric.measure(test_case, _show_indicator=False)

    assert returned_score is not None
    assert isinstance(returned_score, (int, float))
    assert returned_score == metric.score
