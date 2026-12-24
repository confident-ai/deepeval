import re
from typing import Dict, List, Optional

from deepeval.metrics.voice.utils.defects import (
    CALL_RECORDING,
    NO_CALL_AUDIO_REASON,
    call_has_audio,
    DefectShare,
)
from deepeval.metrics.voice.utils.detectors import (
    UNEXPECTED_END_REASONS,
    response_was_owed,
)
from deepeval.metrics.voice.base_metric import BaseDefectMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.test_case import ConversationalTestCase
from deepeval.metrics.voice.utils.call_activity import (
    agent_replies,
    call_end,
    read_call_recording,
)
from deepeval.metrics.voice.utils.events import MOMENT, VoiceEvent, on_call

# Written to the test case's metadata by ConversationSimulator.
STOP_REASON_KEY = "Stop reason"
AGENT_ENDED_CALL_STOP_REASON = "The agent ended the call"
AGENT_HANGUP_END_REASON = "AGENT_HANGUP"
FAREWELL = re.compile(r"\b(bye|goodbye)\b")
CALLS = ("call", "calls")


def _call_wrapped_up(test_case: ConversationalTestCase) -> bool:
    last_caller = next(
        (turn for turn in reversed(test_case.turns) if turn.role == "user"),
        None,
    )
    last_speaker = next(
        (
            turn
            for turn in reversed(test_case.turns)
            if turn.role in ("user", "assistant")
        ),
        None,
    )
    return (
        last_caller is not None and not response_was_owed(last_caller.content)
    ) or (
        last_speaker is not None
        and last_speaker.role == "assistant"
        and FAREWELL.search(last_speaker.content.lower()) is not None
    )


def _unexpected_end_reason(test_case: ConversationalTestCase) -> Optional[str]:
    metadata = test_case.metadata or {}
    end_reason = metadata.get("end_reason") or metadata.get("endReason")
    end_reason = end_reason if isinstance(end_reason, str) else None
    if end_reason and end_reason.upper() in UNEXPECTED_END_REASONS - {
        AGENT_HANGUP_END_REASON
    }:
        return end_reason
    if _call_wrapped_up(test_case):
        return None
    if metadata.get(STOP_REASON_KEY) == AGENT_ENDED_CALL_STOP_REASON:
        return "agent_ended_call"
    if end_reason and end_reason.upper() == AGENT_HANGUP_END_REASON:
        return end_reason
    return None


def _end_events(
    end_reason: Optional[str], key: Dict[str, float], ended_at: Optional[float]
) -> List[VoiceEvent]:
    if not end_reason:
        return []
    return [
        VoiceEvent(
            type="unexpected_end",
            **key,
            end_reason=end_reason,
            mark=MOMENT,
            description=f"Call ended unexpectedly ({end_reason})",
            **({} if ended_at is None else on_call(ended_at, 0.0)),
        )
    ]


class UnexpectedCallEndMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the call ended normally, reading the end reason in the test case `metadata` (`end_reason`, or the simulator's stop reason) and whether the last `turns` wrapped the call up.",
        use_when=[
            "You want to catch calls that ended on an error, an idle timeout or the voice agent hanging up before the conversation was finished.",
            "You are evaluating production calls whose platform reports why each call ended.",
        ],
        avoid_when=[
            "The call kept going but a caller line went unanswered: use failed_response.",
            "You want one score covering every responsiveness failure in the call: use agent_responsiveness.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.RESPONSIVENESS,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means the call did not end unexpectedly. 0 means it ended on an error, a timeout or an agent hangup before the call was wrapped up. A test case is one call, so the score is 1 or 0.",
    )

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        defect_label = "an unexpected end"
        end_reason = _unexpected_end_reason(test_case)
        if call_has_audio(test_case):
            last_turn = len(test_case.turns) - 1
            return DefectShare(
                [last_turn],
                _end_events(
                    end_reason, {"turn": last_turn}, call_end(test_case.turns)
                ),
                [],
                defect_label,
                counted=CALLS,
            )
        replies = agent_replies(test_case, self.use_speech_detection)
        recording = read_call_recording(
            test_case.audio, test_case.agent_channel
        )
        if replies.timing_source != CALL_RECORDING or recording is None:
            return replies.share(
                [],
                [],
                [],
                defect_label,
                no_eligible_reason=NO_CALL_AUDIO_REASON,
                counted=CALLS,
            )
        if not replies.audio:
            return replies.share([], [], [], defect_label, counted=CALLS)
        last_reply = max(replies.audio)
        _, agent, sample_rate = recording
        return replies.share(
            [last_reply],
            _end_events(
                end_reason, replies.key(last_reply), len(agent) / sample_rate
            ),
            [],
            defect_label,
            counted=CALLS,
        )

    @property
    def __name__(self):
        return "Unexpected Call End"
