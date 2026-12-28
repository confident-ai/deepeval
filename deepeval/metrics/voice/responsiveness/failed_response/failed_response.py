from typing import Optional

from deepeval.metrics.voice.utils.call_activity import (
    caller_line_text,
    caller_lines,
    silence_after_line,
)
from deepeval.metrics.voice.utils.defects import (
    CALLER_LINES,
    call_has_audio,
    no_turn_audio_reason,
    DefectShare,
)
from deepeval.metrics.voice.utils.detectors import response_was_owed
from deepeval.metrics.voice.base_metric import BaseDefectMetric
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
from deepeval.metrics.voice.utils.events import RANGE, VoiceEvent


class FailedResponseMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of caller lines in `turns` that needed a reply and got one, flagging lines followed by no assistant turn or by an assistant turn with no `content` and no `audio`.",
        use_when=[
            "You want to catch calls where the voice agent never answers something the caller said.",
            "You want to catch calls that end while the caller is still waiting for a reply.",
        ],
        avoid_when=[
            "The agent did reply with text but the caller could not hear it: use silent_reply.",
            "The agent replied only after the caller repeated themselves: use reprompt.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.RESPONSIVENESS,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means every caller line that needed a reply got one. 0 means none did. Caller lines that end in a sign-off such as thanks or goodbye are not counted.",
    )

    event_question = "Does the AI agent stay silent here instead of answering?"
    event_speaker = "assistant"

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        use_speech_detection: bool = True,
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel] = None,
        eval_mode: Optional[VoiceEvalModeName] = None,
        flaky: bool = False,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self._use_audio_decision_model(audio_decision_model, eval_mode)
        self.use_speech_detection = use_speech_detection

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        defect_label = "no reply from the agent"
        if not call_has_audio(test_case):
            return DefectShare(
                [],
                [],
                [],
                defect_label,
                no_eligible_reason=no_turn_audio_reason(test_case),
                counted=CALLER_LINES,
            )
        turns = test_case.turns
        eligible_turns = []
        defects = []
        for first, last in caller_lines(turns, self.use_speech_detection):
            if not response_was_owed(caller_line_text(turns, first, last)):
                continue
            eligible_turns.append(first)
            reply_turn = next(
                (
                    later
                    for later in range(last + 1, len(turns))
                    if turns[later].role == "assistant"
                ),
                None,
            )
            if reply_turn is None:
                defects.append(
                    VoiceEvent(
                        type="call_ended_without_reply",
                        turn=first,
                        mark=RANGE,
                        description="Call ended without a reply",
                        **silence_after_line(
                            turns, last, self.use_speech_detection
                        ),
                    )
                )
            elif (
                not turns[reply_turn].content.strip()
                and turns[reply_turn].audio is None
            ):
                defects.append(
                    VoiceEvent(
                        type="empty_reply",
                        turn=first,
                        reply_turn=reply_turn,
                        mark=RANGE,
                        description="Agent's reply was empty",
                        **silence_after_line(
                            turns, last, self.use_speech_detection
                        ),
                    )
                )
        return DefectShare(
            eligible_turns,
            defects,
            [],
            defect_label,
            no_eligible_reason="No caller line needed a reply.",
            counted=CALLER_LINES,
        )

    @property
    def __name__(self):
        return "Failed Response"
