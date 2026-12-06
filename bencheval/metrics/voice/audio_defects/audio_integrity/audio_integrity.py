from typing import List, Optional, Union

from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.metrics.voice.audio_defects.abrupt_cutoff.abrupt_cutoff import (
    AbruptCutoffMetric,
)
from bencheval.metrics.voice.audio_defects.audio_clipping.audio_clipping import (
    AudioClippingMetric,
)
from bencheval.metrics.voice.audio_defects.audio_dropout.audio_dropout import (
    AudioDropoutMetric,
)
from bencheval.metrics.voice.audio_defects.audio_loop.audio_loop import (
    AudioLoopMetric,
)
from bencheval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseRollUpMetric,
)
from bencheval.metrics.voice.responsiveness.silent_reply.silent_reply import (
    SilentReplyMetric,
)
from bencheval.metrics.voice.utils.events import VoiceEvent
from bencheval.metrics.voice.utils.roll_up import agent_audio_critical_events
from bencheval.models.base_model import (
    BenchEvalBaseAudioDecisionModel,
    BenchEvalBaseSTT,
)
from bencheval.models.speech_selection import initialize_stt_model
from bencheval.test_case import ConversationalTestCase
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class AudioIntegrityMetric(BaseRollUpMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies that none of five defect checks flagged (abrupt cut-off, looping audio, dropouts, clipping, silent reply), read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "You want one score for whether a voice agent's audio arrived intact across a call.",
            "Screening many calls for broken audio before looking at individual defects.",
        ],
        avoid_when=[
            "You need the score for one defect only: use abrupt_cutoff, audio_loop, audio_dropout, audio_clipping or silent_reply.",
            "You want held tones and dead stretches inside replies: use audio_glitch.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no agent reply had any of the defects; lower means a larger share of replies had at least one. The score is 0 outright when `turns` has no assistant turn or the agent's audio cannot be decoded.",
    )

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        use_speech_detection: bool = True,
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
        self.stt_model = (
            stt_model
            if stt_model is None or isinstance(stt_model, BenchEvalBaseSTT)
            else initialize_stt_model(stt_model)
        )

    def _parts(self) -> List[BaseDefectMetric]:
        return [
            AbruptCutoffMetric(
                use_speech_detection=self.use_speech_detection,
                **self._hybrid_options(),
            ),
            AudioLoopMetric(),
            AudioDropoutMetric(**self._hybrid_options()),
            AudioClippingMetric(),
            SilentReplyMetric(
                use_speech_detection=self.use_speech_detection,
                stt_model=self.stt_model,
                **self._hybrid_options(),
            ),
        ]

    def _critical_events(
        self, test_case: ConversationalTestCase
    ) -> List[VoiceEvent]:
        return agent_audio_critical_events(test_case, self.use_speech_detection)

    @property
    def __name__(self):
        return "Audio Integrity"
