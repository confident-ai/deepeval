from typing import Optional

from bencheval.metrics.voice.utils.defects import (
    agent_reply_measurements,
    DefectShare,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.models.base_model import BenchEvalBaseAudioDecisionModel
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import VoiceEvent, placed
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class AudioDropoutMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies with no dropout, a short gap where the audio falls silent mid-speech and comes back, read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding voice agent replies with brief gaps caused by packet loss or buffer underruns.",
            "Checking streaming stability after a change to transport or text-to-speech.",
        ],
        avoid_when=[
            "The audio goes fully dead for half a second or longer inside a reply: use dead_stream.",
            "The reply has no sound at all: use silent_reply.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no agent reply had an audio dropout; 0 means every agent reply did.",
    )

    event_question = "Does the speaker's audio suddenly drop out or go silent mid-word, then come back?"
    event_speaker = "assistant"

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        audio_decision_model: Optional[BenchEvalBaseAudioDecisionModel] = None,
        eval_mode: Optional[VoiceEvalModeName] = None,
        use_speech_detection: bool = True,
        flaky: bool = False,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self.use_speech_detection = use_speech_detection
        self._use_audio_decision_model(audio_decision_model, eval_mode)

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        defects = [
            VoiceEvent(
                type="audio_dropout",
                **replies.key(turn),
                description=f"Audio dropped out for {duration * 1000:.0f} ms",
                **placed(replies.audio[turn], offset, duration),
            )
            for turn, reply in measurements.items()
            for offset, duration in reply.dropout_spans
        ]
        return replies.share(
            list(measurements),
            defects,
            skipped,
            "audio dropouts",
        )

    @property
    def __name__(self):
        return "Audio Dropout"
