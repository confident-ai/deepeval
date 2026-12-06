from typing import List

from bencheval.metrics.voice.audio_defects.audio_clipping.audio_clipping import (
    AudioClippingMetric,
)
from bencheval.metrics.voice.audio_defects.audio_dropout.audio_dropout import (
    AudioDropoutMetric,
)
from bencheval.metrics.voice.audio_level.background_noise.background_noise import (
    BackgroundNoiseMetric,
)
from bencheval.metrics.voice.audio_level.loudness.loudness import LoudnessMetric
from bencheval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseRollUpMetric,
)
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class SpeechIntelligibilityMetric(BaseRollUpMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures how easy the agent's speech is to hear, as the share of agent replies whose audio has no background noise, loudness, clipping or dropout problem.",
        use_when=[
            "You want one score for whether a listener could make out the agent's replies on a call.",
            "Catching regressions in audio level or signal quality across the assistant turns' audio.",
        ],
        avoid_when=[
            "You need to know which single problem occurred; use background_noise, loudness, audio_clipping or audio_dropout.",
            "You are judging whether the words of the reply were right, not how it sounded; use turn_relevancy.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.SPEECH_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no agent reply had a noise, loudness, clipping or dropout problem; 0 means every agent reply had at least one.",
    )

    def _parts(self) -> List[BaseDefectMetric]:
        return [
            BackgroundNoiseMetric(**self._hybrid_options()),
            LoudnessMetric(),
            AudioClippingMetric(),
            AudioDropoutMetric(**self._hybrid_options()),
        ]

    @property
    def __name__(self):
        return "Speech Intelligibility"
