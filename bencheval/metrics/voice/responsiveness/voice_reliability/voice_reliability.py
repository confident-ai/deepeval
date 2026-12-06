from typing import List, Optional, Union

from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseExchangeRollUpMetric,
)
from bencheval.metrics.voice.utils.events import VoiceEvent
from bencheval.metrics.voice.utils.roll_up import agent_audio_critical_events
from bencheval.models.base_model import (
    BenchEvalBaseSTT,
    BenchEvalBaseAudioDecisionModel,
    BenchEvalBaseSystemOneModel,
)
from bencheval.models.speech_selection import initialize_stt_model
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from bencheval.test_case import ConversationalTestCase


class VoiceReliabilityMetric(BaseExchangeRollUpMetric):
    """Agent Responsiveness and Audio Integrity together."""

    evaluator_info = EvaluatorInfo(
        summary="Measures the share of exchanges in `turns` (a caller line and the assistant reply to it) with no responsiveness or audio defect, combining agent_responsiveness (failed_response, silent_reply, unexpected_call_end, reprompt) with audio_integrity (abrupt_cutoff, audio_loop, audio_dropout, audio_clipping).",
        use_when=[
            "You want one score for whether the call worked: the voice agent answered and its audio arrived intact.",
            "You want a single voice metric to gate a test run on.",
        ],
        avoid_when=[
            "You want to threshold the two halves separately: use agent_responsiveness and audio_integrity.",
            "You want to judge how good the voice sounds rather than whether the call worked: use voice_naturalness or speech_intelligibility.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.RESPONSIVENESS,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no exchange was flagged by any of the combined metrics. 0 means every exchange was flagged, or the call has no assistant turns or assistant audio that cannot be decoded.",
    )

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        use_speech_detection: bool = True,
        system_one_model: Optional[
            Union[str, BenchEvalBaseSystemOneModel]
        ] = None,
        stt_model: Optional[Union[str, BenchEvalBaseSTT]] = None,
        audio_decision_model: Optional[BenchEvalBaseAudioDecisionModel] = None,
        eval_mode: Optional[VoiceEvalModeName] = None,
        flaky: bool = False,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
            audio_decision_model=audio_decision_model,
            eval_mode=eval_mode,
        )
        self.use_speech_detection = use_speech_detection
        self.system_one_model = system_one_model
        self.stt_model = (
            stt_model
            if stt_model is None or isinstance(stt_model, BenchEvalBaseSTT)
            else initialize_stt_model(stt_model)
        )

    def _parts(self) -> List[BaseDefectMetric]:
        # Audio Integrity imports this package, so a top-level import is
        # circular.
        from bencheval.metrics.voice.audio_defects.audio_integrity.audio_integrity import (
            AudioIntegrityMetric,
        )
        from bencheval.metrics.voice.responsiveness.agent_responsiveness.agent_responsiveness import (
            AgentResponsivenessMetric,
        )

        parts: List[BaseDefectMetric] = []
        for part in [
            *AgentResponsivenessMetric(
                use_speech_detection=self.use_speech_detection,
                system_one_model=self.system_one_model,
                stt_model=self.stt_model,
                **self._hybrid_options(),
            )._parts(),
            *AudioIntegrityMetric(
                use_speech_detection=self.use_speech_detection,
                stt_model=self.stt_model,
                **self._hybrid_options(),
            )._parts(),
        ]:
            if all(part.__name__ != kept.__name__ for kept in parts):
                parts.append(part)
        return parts

    def _critical_events(
        self, test_case: ConversationalTestCase
    ) -> List[VoiceEvent]:
        return agent_audio_critical_events(test_case, self.use_speech_detection)

    @property
    def __name__(self):
        return "Voice Reliability"
