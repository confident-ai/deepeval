from typing import Optional

from bencheval.metrics.voice.utils.analysis import (
    PITCH_BASE_MIN_FRAMES,
    PITCH_BASE_MIN_VOICED_SECONDS,
    semitones,
)
from bencheval.metrics.voice.utils.defects import (
    MIN_COMPARED_REPLIES,
    agent_reply_measurements,
    DefectShare,
    shifts_from_typical,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import VoiceEvent


class PitchConsistencyMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of assistant replies in `turns` whose base pitch stays within `max_shift_semitones` of the agent's typical pitch across its other replies.",
        use_when=[
            "You want to catch a voice that sits noticeably higher or lower in some replies than in the rest of the call.",
            "You suspect the voice or speech settings change partway through a call.",
        ],
        avoid_when=[
            "You want to judge pitch movement inside a single reply, such as a monotone delivery: use pitch_variation.",
            "You want to know whether the speaker sounds like the same person throughout, not only at the same pitch: use voice_consistency.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.PROSODY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means every assistant reply kept the agent's typical pitch. 0 means every compared reply was shifted. At least a few replies with voiced speech are needed, otherwise there is no score.",
    )

    # Each reply is judged on its base pitch: the low end the voice keeps
    # returning to. On real calls that stays within 3 semitones of the
    # agent's other replies in all but about 1 reply in 1,000.
    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        max_shift_semitones: int = 3,
        use_speech_detection: bool = True,
        flaky: bool = False,
    ):
        if max_shift_semitones <= 0:
            raise ValueError("max_shift_semitones must be greater than 0.")
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self.use_speech_detection = use_speech_detection
        self.max_shift_semitones = max_shift_semitones

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        levels = {}
        check_levels = {}
        for turn, reply in measurements.items():
            if reply.voiced_pitch_frames < PITCH_BASE_MIN_FRAMES:
                skipped.append(
                    {
                        **replies.key(turn),
                        "error": "Reply has under "
                        f"{PITCH_BASE_MIN_VOICED_SECONDS:g}s of voiced speech to "
                        "follow its pitch.",
                    }
                )
                continue
            levels[turn] = semitones(reply.pitch_base_hz, 1.0)
            check_levels[turn] = semitones(reply.pitch_base_check_hz, 1.0)
        # A shift only counts as far as both readings of the low end agree:
        # a few creaky frames move one of them, a changed voice moves both.
        check_shifts = shifts_from_typical(check_levels)
        shifts = {
            turn: (
                min(shift, check_shifts[turn], key=abs)
                if shift * check_shifts[turn] > 0
                else 0.0
            )
            for turn, shift in shifts_from_typical(levels).items()
        }
        defects = [
            VoiceEvent(
                type="pitch_shift",
                **replies.key(turn),
                pitch_base_hz=round(measurements[turn].pitch_base_hz, 1),
                shift_semitones=round(shift, 1),
                description=f"Voice sat {abs(shift):.0f} semitones "
                f"{'higher' if shift > 0 else 'lower'} than in the agent's "
                "other replies",
            )
            for turn, shift in shifts.items()
            if abs(shift) > self.max_shift_semitones
        ]
        return replies.share(
            list(levels),
            defects,
            skipped,
            f"a pitch over {self.max_shift_semitones} semitones off the "
            "agent's typical pitch",
            no_eligible_reason=f"At least {MIN_COMPARED_REPLIES} assistant "
            "replies with voiced speech are needed to compare their pitch.",
            min_eligible_turns=MIN_COMPARED_REPLIES,
        )

    @property
    def __name__(self):
        return "Pitch Consistency"
