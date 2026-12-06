from bencheval.metrics.voice.utils.defects import (
    agent_reply_measurements,
    DefectShare,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.test_case import ConversationalTestCase
from bencheval.metrics.voice.utils.events import VoiceEvent, placed
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class AudioLoopMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies in which no stretch of audio repeats back to back, as a stuck buffer does, read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding voice agent replies where the same fraction of a second to two seconds of sound plays over and over.",
            "Checking for stuck or replayed buffers after a change to the streaming pipeline.",
        ],
        avoid_when=[
            "A single steady tone or buzz is held instead of speech: use held_tone.",
            "You want one score across all audio defects: use audio_integrity.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means no agent reply had looping audio; 0 means every agent reply did.",
    )

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        measurements, skipped = agent_reply_measurements(
            test_case, self.use_speech_detection
        )
        defects = [
            VoiceEvent(
                type="audio_loop",
                **replies.key(turn),
                description=f"Audio repeated for {duration:.1f}s",
                **placed(replies.audio[turn], offset, duration),
            )
            for turn, reply in measurements.items()
            for offset, duration in reply.loop_spans
        ]
        return replies.share(
            list(measurements),
            defects,
            skipped,
            "looping audio",
        )

    @property
    def __name__(self):
        return "Audio Loop"
