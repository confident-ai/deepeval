from typing import Optional

from bencheval.metrics.voice.utils.analysis import NOISE_MIN_SECONDS
from bencheval.metrics.voice.utils.defects import (
    agent_reply_measurements,
    DefectShare,
    audible_replies,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.models.base_model import BenchEvalBaseAudioDecisionModel
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import VoiceEvent
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class BackgroundNoiseMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies whose estimated speech-to-noise ratio is at least `min_snr_db` (18 dB by default), read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding voice agent replies with hiss, hum or other noise behind the voice.",
            "Checking that the noise floor stays low after a change to text-to-speech or the phone line.",
        ],
        avoid_when=[
            "You want to know whether the words can be understood, whatever the cause: use speech_intelligibility.",
            "The unwanted sound is the agent's own voice coming back: use echo.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means every measured agent reply was at or above the minimum speech-to-noise ratio; 0 means every one was below it. Replies under 2 seconds are skipped.",
    )

    event_question = "Is there distracting background noise behind the speaker?"
    event_speaker = "assistant"

    # 3 dB above the +15 dB speech-to-noise minimum for intelligible speech.
    # Clean phone lines read 19 dB and up.
    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        min_snr_db: int = 18,
        audio_decision_model: Optional[BenchEvalBaseAudioDecisionModel] = None,
        eval_mode: Optional[VoiceEvalModeName] = None,
        use_speech_detection: bool = True,
        flaky: bool = False,
    ):
        if min_snr_db < 0:
            raise ValueError("min_snr_db must be 0 or more.")
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self.use_speech_detection = use_speech_detection
        self._use_audio_decision_model(audio_decision_model, eval_mode)
        self.min_snr_db = min_snr_db

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        measurements = audible_replies(measurements, skipped, replies.event_key)
        eligible_turns = []
        defects = []
        for turn, reply in measurements.items():
            if reply.duration < NOISE_MIN_SECONDS:
                skipped.append(
                    {
                        **replies.key(turn),
                        "error": f"Reply is under {NOISE_MIN_SECONDS:g} "
                        "seconds, too short to measure its noise.",
                    }
                )
                continue
            eligible_turns.append(turn)
            if reply.estimated_snr_db < self.min_snr_db:
                defects.append(
                    VoiceEvent(
                        type="background_noise",
                        **replies.key(turn),
                        estimated_snr_db=round(reply.estimated_snr_db, 1),
                        description="Background noise was high (SNR "
                        f"{reply.estimated_snr_db:.0f} dB)",
                    )
                )
        return replies.share(
            eligible_turns,
            defects,
            skipped,
            f"background noise under {self.min_snr_db} dB signal-to-noise",
            no_eligible_reason="No assistant reply was long enough to "
            "measure its background noise.",
        )

    @property
    def __name__(self):
        return "Background Noise"
