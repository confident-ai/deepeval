from typing import List

from bencheval.metrics.voice.audio_level.loudness_consistency.loudness_consistency import (
    LoudnessConsistencyMetric,
)
from bencheval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseRollUpMetric,
)
from bencheval.metrics.voice.prosody.pitch_consistency.pitch_consistency import (
    PitchConsistencyMetric,
)
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class VoiceConsistencyMetric(BaseRollUpMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the agent's voice stays the same through the call, as the share of agent replies whose pitch and loudness stay close to the call's typical reply.",
        use_when=[
            "Detecting a voice that changes mid-call, such as a fallback voice or a hand-off to another agent.",
            "You want one score covering both pitch and loudness drift across the assistant turns' audio.",
        ],
        avoid_when=[
            "You only care about one of the two; use pitch_consistency or loudness_consistency.",
            "You are judging how natural or clean each reply sounds on its own; use voice_naturalness or speech_intelligibility.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.SPEECH_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means no agent reply shifted in pitch or loudness from the call's typical reply; 0 means every agent reply did.",
    )

    has_hybrid_parts = False

    def _parts(self) -> List[BaseDefectMetric]:
        return [PitchConsistencyMetric(), LoudnessConsistencyMetric()]

    @property
    def __name__(self):
        return "Voice Consistency"
