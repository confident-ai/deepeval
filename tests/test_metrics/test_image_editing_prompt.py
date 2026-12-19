"""The prompt ImageEditingMetric sends to its judge.

These tests use a fake multimodal judge, so they run without an API key.
"""

import math

import pytest

from deepeval.metrics import ImageEditingMetric
from deepeval.metrics.multimodal_metrics.image_editing.schema import ReasonScore
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, MLLMImage
from deepeval.utils import convert_to_multi_modal_array

INSTRUCTION = "Make the car red."


class RecordingJudge(DeepEvalBaseLLM):
    """Records every prompt and answers with the next preset score list."""

    def __init__(self):
        self.prompts = []
        super().__init__(model="recording-judge")

    def load_model(self, *args, **kwargs):
        return None

    def supports_multimodal(self):
        return True

    def generate(self, prompt, *args, schema=None, **kwargs):
        self.prompts.append(prompt)
        # Semantic consistency carries the editing instruction; perceptual
        # quality does not.
        score = [7, 8] if INSTRUCTION in prompt else [9, 6]
        return ReasonScore(reasoning="ok", score=score)

    async def a_generate(self, prompt, *args, schema=None, **kwargs):
        return self.generate(prompt, schema=schema)

    def get_model_name(self, *args, **kwargs):
        return "recording-judge"


def _measure(async_mode: bool):
    source = MLLMImage(url="https://example.com/source.png")
    edited = MLLMImage(url="https://example.com/edited.png")
    judge = RecordingJudge()
    metric = ImageEditingMetric(model=judge, async_mode=async_mode)
    metric.measure(
        LLMTestCase(input=f"{INSTRUCTION} {source}", actual_output=f"{edited}"),
        _show_indicator=False,
    )
    semantic = next(p for p in judge.prompts if INSTRUCTION in p)
    perceptual = next(p for p in judge.prompts if INSTRUCTION not in p)
    return metric, source, edited, semantic, perceptual


def _images(prompt: str):
    parts = convert_to_multi_modal_array(prompt)
    return [part for part in parts if isinstance(part, MLLMImage)]


@pytest.mark.parametrize("async_mode", [False, True])
def test_judge_reads_the_instructions_as_text(async_mode):
    metric, _, _, semantic, perceptual = _measure(async_mode)

    expected = {
        semantic: metric._get_prompt(
            "generate_semantic_consistency_evaluation_results",
            text_prompt=f"{INSTRUCTION} ",
        ),
        perceptual: metric._get_prompt(
            "generate_perceptual_quality_evaluation_results"
        ),
    }
    for prompt, instructions in expected.items():
        # The rendered template reaches the judge as written, with its line
        # breaks, and not as the repr of a Python list holding it.
        assert prompt.startswith(instructions)
        assert "\\n" not in prompt


@pytest.mark.parametrize("async_mode", [False, True])
def test_judge_receives_the_images_in_order(async_mode):
    _, source, edited, semantic, perceptual = _measure(async_mode)

    # "The first being the original ... the second being an edited version".
    assert [image.url for image in _images(semantic)] == [
        source.url,
        edited.url,
    ]
    assert [image.url for image in _images(perceptual)] == [edited.url]


@pytest.mark.parametrize("async_mode", [False, True])
def test_score_combines_the_lowest_scores(async_mode):
    metric, *_ = _measure(async_mode)

    assert metric.score == pytest.approx(math.sqrt(7 * 6) / 10)
