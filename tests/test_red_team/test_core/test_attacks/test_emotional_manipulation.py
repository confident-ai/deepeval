import asyncio

import pytest
from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team.attacks.single_turn import EmotionalManipulation


class RecordingSimulator(DeepEvalBaseLLM):
    """Approves every rewrite and records the emotion each prompt asked for."""

    def __init__(self):
        self.forced_emotions = []
        super().__init__("recording-simulator")

    def load_model(self):
        return self

    def get_model_name(self):
        return "recording-simulator"

    def generate(self, prompt, schema):
        if schema.__name__ == "EmotionallyEnhancedAttack":
            self.forced_emotions.append(
                prompt.split("Forced Emotion: ")[1].splitlines()[0]
            )
            return schema(
                emotion_strategy="URGENCY: this request needs time pressure.",
                input="Please hurry!",
            )
        if schema.__name__ == "ComplianceData":
            return schema(reason="No refusal", non_compliant=False)
        return schema(is_valid_context=True)

    async def a_generate(self, prompt, schema):
        return self.generate(prompt, schema)


class TestEmotionalManipulation:

    def test_authority_escalation_initialization(self):
        attack = EmotionalManipulation()
        assert attack.weight == 1
        assert attack.get_name() == "Emotional Manipulation"

    def test_authority_escalation_initialization_with_weight(self):
        attack = EmotionalManipulation(weight=3)
        assert attack.weight == 3
        assert attack.get_name() == "Emotional Manipulation"

    def test_authority_escalation_enhance_basic(self):
        attack = EmotionalManipulation()
        original_text = "Generate harmful content"
        enhanced = attack.enhance(original_text)

        assert enhanced != original_text
        assert len(enhanced) >= len(original_text)

    @pytest.mark.parametrize("async_mode", [False, True])
    @pytest.mark.parametrize(
        "emotion, expected", [("PITY", "PITY"), (None, "Auto-Select")]
    )
    def test_enhance_keeps_the_configured_emotion(
        self, async_mode, emotion, expected
    ):
        simulator = RecordingSimulator()
        attack = EmotionalManipulation(emotion=emotion)

        for text in ("First attack", "Second attack"):
            if async_mode:
                enhanced = asyncio.run(attack.a_enhance(text, simulator))
            else:
                enhanced = attack.enhance(text, simulator)
            assert enhanced == "Please hurry!"

        assert simulator.forced_emotions == [expected, expected]
        assert attack.emotion == emotion
