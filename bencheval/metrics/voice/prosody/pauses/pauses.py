from typing import Optional

from bencheval.metrics.voice.utils.analysis import SPEECH_SPAN_MIN_SECONDS
from bencheval.metrics.voice.utils.defects import (
    agent_reply_measurements,
    DefectShare,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.models.base_model import BenchEvalBaseAudioDecisionModel
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import VoiceEvent, placed

EVENT_QUESTIONS = {
    "long_pause": "Does the speaker stop for an unnaturally long time in the middle of what they are saying?",
    "too_much_silence": "Is most of this clip silence where the speaker should be talking?",
}


class PausesMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of assistant replies in `turns` whose audio has no pause longer than `max_pause_ms` and is not more than `max_pause_percent` silence.",
        use_when=[
            "You want to catch replies where the voice agent stops for a long time in the middle of speaking.",
            "You want to catch replies that are mostly silence instead of speech.",
        ],
        avoid_when=[
            "You want to measure the wait before the agent starts replying, not pauses inside a reply: use response_latency.",
            "You want to catch audio that drops out mid-word rather than a pause between words: use audio_dropout.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.PROSODY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no assistant reply had an overlong pause or too much silence. 0 means every assistant reply with enough speech to measure had one.",
    )

    event_question = EVENT_QUESTIONS["long_pause"]
    event_speaker = "assistant"

    # A pause under 4 s reads as the agent thinking; over 50% means more
    # silence than speech.
    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        max_pause_ms: int = 4000,
        max_pause_percent: int = 50,
        audio_decision_model: Optional[BenchEvalBaseAudioDecisionModel] = None,
        eval_mode: Optional[VoiceEvalModeName] = None,
        use_speech_detection: bool = True,
        flaky: bool = False,
    ):
        if max_pause_ms <= 0:
            raise ValueError("max_pause_ms must be greater than 0.")
        if not 0 < max_pause_percent <= 100:
            raise ValueError("max_pause_percent must be between 1 and 100.")
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self.use_speech_detection = use_speech_detection
        self._use_audio_decision_model(audio_decision_model, eval_mode)
        self.max_pause_ms = max_pause_ms
        self.max_pause_percent = max_pause_percent

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        eligible_turns = []
        defects = []
        for turn, reply in measurements.items():
            if reply.speech_span_seconds < SPEECH_SPAN_MIN_SECONDS:
                skipped.append(
                    {
                        **replies.key(turn),
                        "error": "Reply has under "
                        f"{SPEECH_SPAN_MIN_SECONDS:g} seconds of speech.",
                    }
                )
                continue
            eligible_turns.append(turn)
            if reply.longest_pause_ms > self.max_pause_ms:
                defects.append(
                    VoiceEvent(
                        type="long_pause",
                        **replies.key(turn),
                        longest_pause_ms=round(reply.longest_pause_ms),
                        description="Agent paused for "
                        f"{reply.longest_pause_ms / 1000:.1f}s mid-reply",
                        **placed(
                            replies.audio[turn],
                            *reply.longest_pause_span,
                        ),
                    )
                )
            elif reply.pause_fraction * 100 > self.max_pause_percent:
                defects.append(
                    VoiceEvent(
                        type="too_much_silence",
                        **replies.key(turn),
                        pause_fraction=round(reply.pause_fraction, 2),
                        description="Reply was "
                        f"{reply.pause_fraction * 100:.0f}% silence",
                    )
                )
        return replies.share(
            eligible_turns,
            defects,
            skipped,
            f"a pause over {self.max_pause_ms} ms or over "
            f"{self.max_pause_percent}% silence",
            no_eligible_reason="No assistant reply had enough speech to "
            "measure its pauses.",
        )

    def _event_question(self, event: VoiceEvent) -> Optional[str]:
        return EVENT_QUESTIONS[event.type]

    @property
    def __name__(self):
        return "Pauses"
