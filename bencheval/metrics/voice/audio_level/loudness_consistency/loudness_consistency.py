from typing import Optional

from bencheval.metrics.voice.utils.defects import (
    MIN_COMPARED_REPLIES,
    agent_reply_measurements,
    DefectShare,
    shifts_from_typical,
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


class LoudnessConsistencyMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies whose speech level stays within `max_shift_db` (7 dB by default) of the call's median reply level, read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding replies that are noticeably louder or quieter than the rest of the same call.",
            "Checking that a voice agent keeps one volume across a call, for example when it switches voices or audio sources.",
        ],
        avoid_when=[
            "You want to check the level against a fixed acceptable range: use loudness.",
            "The volume changes inside a single reply: use volume_variance.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means every agent reply was close to the agent's typical loudness on the call; 0 means every reply was off by more than the allowed shift. No score is given with fewer than 3 usable replies.",
    )

    # A 3 dB change is just perceptible and 5 dB noticeable; past 7 dB a
    # reply sounds wrong next to the others.
    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        max_shift_db: int = 7,
        use_speech_detection: bool = True,
        flaky: bool = False,
    ):
        if max_shift_db <= 0:
            raise ValueError("max_shift_db must be greater than 0.")
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self.use_speech_detection = use_speech_detection
        self.max_shift_db = max_shift_db

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        measurements = spoken_replies(measurements, skipped, replies.event_key)
        levels = {
            turn: reply.speech_dbfs for turn, reply in measurements.items()
        }
        defects = [
            VoiceEvent(
                type="loudness_shift",
                **replies.key(turn),
                speech_dbfs=round(levels[turn], 1),
                shift_db=round(shift, 1),
                description=f"Reply was {abs(shift):.0f} dB "
                f"{'louder' if shift > 0 else 'quieter'} than usual",
            )
            for turn, shift in shifts_from_typical(levels).items()
            if abs(shift) > self.max_shift_db
        ]
        return replies.share(
            list(levels),
            defects,
            skipped,
            f"a loudness over {self.max_shift_db} dB off the agent's "
            "typical loudness",
            no_eligible_reason=f"At least {MIN_COMPARED_REPLIES} decodable "
            "assistant replies are needed to compare their loudness.",
            min_eligible_turns=MIN_COMPARED_REPLIES,
        )

    @property
    def __name__(self):
        return "Loudness Consistency"
