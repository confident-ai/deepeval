from bencheval.metrics.voice.utils.defects import (
    agent_glitch_events,
    DefectShare,
)
from bencheval.metrics.voice.base_metric import BaseDefectMetric
from bencheval.metrics.voice.utils.call_activity import agent_replies
from bencheval.test_case import ConversationalTestCase
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)


class AudioClippingMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies whose audio is not clipped, meaning its samples do not sit at full scale, read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding voice agent replies distorted because the output gain is too high.",
            "Checking audio after a change to text-to-speech, gain or encoding settings.",
        ],
        avoid_when=[
            "You want to know whether replies are too loud or too quiet without being distorted: use loudness.",
            "You want one score across all audio defects: use audio_integrity.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means no agent reply had clipped audio; 0 means every agent reply did.",
    )

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        eligible_turns, events, skipped = agent_glitch_events(
            test_case, self.use_speech_detection
        )
        defects = [
            event.model_copy(update={"description": "Audio was clipped"})
            for event in events
            if event.type == "clipping"
        ]
        return replies.share(
            eligible_turns,
            defects,
            skipped,
            "clipped audio",
        )

    @property
    def __name__(self):
        return "Audio Clipping"
