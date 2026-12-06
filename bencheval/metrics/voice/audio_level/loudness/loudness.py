from typing import Optional

from bencheval.metrics.voice.utils.defects import (
    agent_reply_measurements,
    DefectShare,
    spoken_replies,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import VoiceEvent
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class LoudnessMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies whose speech level falls between `min_dbfs` and `max_dbfs` (-32 to -10 dBFS by default), read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding voice agent replies that are too quiet or too loud for a caller.",
            "Checking output gain after a change to text-to-speech or telephony settings.",
        ],
        avoid_when=[
            "The level is acceptable but jumps from one reply to the next: use loudness_consistency.",
            "The volume fades or swells inside a single reply: use volume_variance.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means every agent reply with enough speech was inside the loudness range; 0 means every one was too quiet or too loud.",
    )

    # Phone speech sits near -22 dBFS on this scale: quiet is 10 dB (half as
    # loud) below it, and listeners called replies above -10 dBFS too loud.
    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        min_dbfs: int = -32,
        max_dbfs: int = -10,
        use_speech_detection: bool = True,
        flaky: bool = False,
    ):
        if min_dbfs >= max_dbfs:
            raise ValueError("min_dbfs must be lower than max_dbfs.")
        if max_dbfs > 0:
            raise ValueError("max_dbfs must be 0 or lower.")
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self.use_speech_detection = use_speech_detection
        self.min_dbfs = min_dbfs
        self.max_dbfs = max_dbfs

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        measurements = spoken_replies(measurements, skipped, replies.event_key)
        defects = []
        for turn, reply in measurements.items():
            if reply.speech_dbfs < self.min_dbfs:
                event_type = "too_quiet"
            elif reply.speech_dbfs > self.max_dbfs:
                event_type = "too_loud"
            else:
                continue
            defects.append(
                VoiceEvent(
                    type=event_type,
                    **replies.key(turn),
                    speech_dbfs=round(reply.speech_dbfs, 1),
                    description=f"Reply was {event_type.replace('_', ' ')} "
                    f"({reply.speech_dbfs:.0f} dBFS)",
                )
            )
        return replies.share(
            list(measurements),
            defects,
            skipped,
            f"speech outside {self.min_dbfs} to {self.max_dbfs} dBFS",
        )

    @property
    def __name__(self):
        return "Loudness"
