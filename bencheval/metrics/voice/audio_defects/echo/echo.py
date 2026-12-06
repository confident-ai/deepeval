from typing import Optional

from bencheval.metrics.voice.audio_defects.echo.utils import (
    ECHO_MIN_REPLY_SECONDS,
    speaker_leak,
)
from bencheval.metrics.voice.utils.speech_detection import (
    SPEECH_MIN_PROBABILITY,
    speech_probabilities,
)
from bencheval.metrics.voice.utils.call_activity import (
    read_call_recording,
    recording_activity,
)
from bencheval.metrics.voice.utils.defects import (
    CALL_RECORDING,
    DefectShare,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.models.base_model import BenchEvalBaseAudioDecisionModel
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import (
    WHOLE_REPLY,
    VoiceEvent,
    on_call,
)
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)

DEFECT_LABEL = "an echo"
# A chime or hold tone coming back is not the agent's voice echoing.
ECHO_MIN_SPEECH_SHARE = 0.5


def _is_speech(samples, sample_rate: int) -> bool:
    probabilities = speech_probabilities(samples, sample_rate)
    heard = [value >= SPEECH_MIN_PROBABILITY for value in probabilities]
    return bool(heard) and sum(heard) / len(heard) >= ECHO_MIN_SPEECH_SHARE


class EchoMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies that do not come back as an echo on the caller's channel, using the stereo call recording in the test case's `audio` with `agent_channel` marking the agent's side.",
        use_when=[
            "Finding calls where the agent's own voice leaks back through the caller's line.",
            "Explaining why a voice agent interrupts itself or reacts to its own speech.",
        ],
        avoid_when=[
            "The test case has only per-turn audio and no stereo call recording, so there is nothing to compare: use audio_integrity for defects in the agent's own audio.",
            "The unwanted sound is noise behind the agent's voice, not a copy of it: use background_noise.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no agent reply of one second or longer echoed back on the caller's channel; 0 means every such reply did. No score is given without a stereo call recording.",
    )

    event_question = "Can the AI agent's own voice be heard echoed back on this caller's line?"
    event_speaker = "user"

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        use_speech_detection: bool = True,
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
        )
        self._use_audio_decision_model(audio_decision_model, eval_mode)
        self.use_speech_detection = use_speech_detection

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        agent_channel = test_case.agent_channel
        channels = read_call_recording(test_case.audio, agent_channel)
        # Agent sound is read the same way with or without speech detection.
        activity = recording_activity(test_case.audio, False, agent_channel)
        if channels is None or activity is None:
            return DefectShare(
                [],
                [],
                [],
                DEFECT_LABEL,
                no_eligible_reason="Echo needs a stereo call recording "
                "(the test case's audio) with the caller on one channel and "
                "the agent on the other.",
                event_key="reply_start",
            )
        caller, agent, sample_rate = channels
        eligible = []
        defects = []
        for span in activity.agent:
            if span.end - span.start < ECHO_MIN_REPLY_SECONDS:
                continue
            at = round(span.start, 2)
            eligible.append(at)
            leak = speaker_leak(
                agent, caller, sample_rate, span.start, span.end
            )
            if leak is not None and self.use_speech_detection:
                first = int(span.start * sample_rate)
                last = int(span.end * sample_rate)
                if not _is_speech(agent[first:last], sample_rate):
                    leak = None
            if leak is not None:
                delay, level = leak
                defects.append(
                    VoiceEvent(
                        type="echo",
                        reply_start=at,
                        delay_seconds=round(delay, 3),
                        level_db=round(level, 1),
                        mark=WHOLE_REPLY,
                        description="Agent's voice echoed back from the "
                        "caller's side",
                        # Where the copy is heard, not where the agent said it.
                        **on_call(span.start + delay, span.end - span.start),
                    )
                )
        return DefectShare(
            eligible,
            defects,
            [],
            DEFECT_LABEL,
            no_eligible_reason="The agent never spoke for "
            f"{ECHO_MIN_REPLY_SECONDS:g} seconds or more on the call recording.",
            event_key="reply_start",
            timing_source=CALL_RECORDING,
        )

    @property
    def __name__(self):
        return "Echo"
