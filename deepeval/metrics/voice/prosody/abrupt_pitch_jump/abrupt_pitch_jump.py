from typing import Optional

from pydantic import PrivateAttr

from deepeval.metrics.voice.utils.defects import (
    agent_reply_measurements,
    DefectShare,
)
from deepeval.metrics.voice.base_metric import BaseDefectMetric
from deepeval.metrics.voice.utils.call_activity import (
    AgentReplies,
    agent_replies,
)
from deepeval.config.voice_eval_mode import VoiceEvalModeName
from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.test_case import ConversationalTestCase
from deepeval.metrics.voice.utils.analysis import (
    PITCH_FRAME_MS,
    PITCH_JUMP_ABOVE_RANGE_SEMITONES,
    PITCH_RANGE_TOP_PERCENTILE,
    PITCH_STEP_RANGE_PERCENTILE,
    percentile,
    semitones,
)
from deepeval.metrics.voice.utils.events import MOMENT, VoiceEvent, placed

PITCH_FRAME_SECONDS = PITCH_FRAME_MS / 1000


class _PitchJump(VoiceEvent):
    # DefectShare copies each event to add timing information.
    _detected_by_rule: bool = PrivateAttr(default=False)


class AbruptPitchJumpMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of assistant replies in `turns` whose audio has no sudden pitch jump above the voice's usual range, the kind that sounds like a glitch or a voice crack.",
        use_when=[
            "You want to catch synthesized speech that glitches or cracks to a much higher pitch mid-reply.",
            "You are comparing voices or speech settings for pitch artifacts.",
        ],
        avoid_when=[
            "You want to know whether a reply sounds flat or swings in pitch overall: use pitch_variation.",
            "You want to know whether the voice's pitch level changed from one reply to the next: use pitch_consistency.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.PROSODY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no assistant reply had an abrupt pitch jump. 0 means every assistant reply with voiced speech had one.",
    )

    event_question = (
        "Does the speaker's voice suddenly jump to a different pitch, as if "
        "it glitched or cracked?"
    )
    event_speaker = "assistant"

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel] = None,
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
        voiced = [
            pitch
            for reply in measurements.values()
            for pitch in reply.voiced_pitches_hz
        ]
        eligible_turns = []
        defects = []
        for turn, reply in measurements.items():
            if not reply.voiced_pitch_frames:
                skipped.append(
                    {
                        **replies.key(turn),
                        "error": "Reply has no voiced speech.",
                    }
                )
                continue
            eligible_turns.append(turn)
            if self.audio_decision_model is not None:
                # A stressed word steps up just like a glitch does, and only
                # a listener can tell them apart: with an audio decision
                # model, each step up into the top of the voice's range is a
                # moment for it to hear.
                certain = [
                    at
                    for at, landing_hz in zip(
                        reply.pitch_jump_times, reply.pitch_jump_landings_hz
                    )
                    if semitones(
                        landing_hz,
                        percentile(voiced, PITCH_RANGE_TOP_PERCENTILE),
                    )
                    >= PITCH_JUMP_ABOVE_RANGE_SEMITONES
                ]
                for at, landing_hz in zip(
                    reply.pitch_step_times, reply.pitch_step_landings_hz
                ):
                    if landing_hz < percentile(
                        voiced, PITCH_STEP_RANGE_PERCENTILE
                    ):
                        continue
                    jump = self._jump(
                        replies, turn, at, "Pitch jumped abruptly"
                    )
                    jump._detected_by_rule = any(
                        abs(at - sure) <= PITCH_FRAME_SECONDS
                        for sure in certain
                    )
                    defects.append(jump)
                continue
            for at, landing_hz in zip(
                reply.pitch_jump_times, reply.pitch_jump_landings_hz
            ):
                above_range = semitones(
                    landing_hz, percentile(voiced, PITCH_RANGE_TOP_PERCENTILE)
                )
                if above_range < PITCH_JUMP_ABOVE_RANGE_SEMITONES:
                    continue
                defects.append(
                    self._jump(
                        replies,
                        turn,
                        at,
                        "Pitch jumped abruptly to "
                        f"{above_range:.0f} semitones above the voice's "
                        "usual range",
                        pitch_hz=round(landing_hz, 1),
                    )
                )
        return replies.share(
            eligible_turns,
            defects,
            skipped,
            "an abrupt pitch jump",
            no_eligible_reason="No assistant reply had voiced speech to "
            "follow its pitch.",
        )

    def _counts_unheard(self, event: VoiceEvent) -> bool:
        # A step flagged only for the model to hear doesn't count unheard;
        # one the pitch rule alone would flag still does.
        return isinstance(event, _PitchJump) and event._detected_by_rule

    @staticmethod
    def _jump(
        replies: AgentReplies,
        reply_key: float,
        at: float,
        description: str,
        **measured,
    ) -> _PitchJump:
        # The step sits between two 40 ms frames; mark both.
        return _PitchJump(
            type="pitch_jump",
            **replies.key(reply_key),
            mark=MOMENT,
            description=description,
            **measured,
            **placed(
                replies.audio[reply_key],
                max(0.0, at - PITCH_FRAME_SECONDS),
                2 * PITCH_FRAME_SECONDS,
            ),
        )

    @property
    def __name__(self):
        return "Abrupt Pitch Jump"
