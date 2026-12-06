from typing import List

from bencheval.metrics.voice.audio_defects.audio_clipping.audio_clipping import (
    AudioClippingMetric,
)
from bencheval.metrics.voice.audio_defects.audio_dropout.audio_dropout import (
    AudioDropoutMetric,
)
from bencheval.metrics.voice.audio_defects.audio_loop.audio_loop import (
    AudioLoopMetric,
)
from bencheval.metrics.voice.audio_level.background_noise.background_noise import (
    BackgroundNoiseMetric,
)
from bencheval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseRollUpMetric,
)
from bencheval.metrics.voice.prosody.pauses.pauses import PausesMetric
from bencheval.metrics.voice.prosody.pitch_variation.pitch_variation import (
    PitchVariationMetric,
)
from bencheval.metrics.voice.prosody.speaking_rate.speaking_rate import (
    SpeakingRateMetric,
)
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class VoiceNaturalnessMetric(BaseRollUpMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures how natural the agent's speech sounds, as the share of agent replies whose audio has no clipping, dropout, repeated audio, long pause, background noise, speaking rate or pitch variation problem.",
        use_when=[
            "You want one score for whether the agent's replies sound like normal speech rather than glitchy, flat or badly paced audio.",
            "Catching regressions in a text-to-speech voice across the assistant turns' audio.",
        ],
        avoid_when=[
            "You only need to know whether the speech can be heard clearly; use speech_intelligibility.",
            "You need to know which single problem occurred; use the specific metric, such as speaking_rate, pauses, pitch_variation or audio_loop.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.SPEECH_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no agent reply had any of the audio or prosody problems; 0 means every agent reply had at least one.",
    )

    def _parts(self) -> List[BaseDefectMetric]:
        return [
            AudioClippingMetric(),
            AudioDropoutMetric(**self._hybrid_options()),
            AudioLoopMetric(),
            PausesMetric(**self._hybrid_options()),
            BackgroundNoiseMetric(**self._hybrid_options()),
            SpeakingRateMetric(**self._hybrid_options()),
            PitchVariationMetric(**self._hybrid_options()),
        ]

    @property
    def __name__(self):
        return "Voice Naturalness"
