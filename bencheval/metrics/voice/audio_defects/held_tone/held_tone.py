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


class HeldToneMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies with no held tone, a single steady pitch sustained far longer than the voice ever holds one, read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding text-to-speech artifacts such as a buzz or drone held after or inside a reply.",
            "Catching sounds a transcript cannot show, because they contain no words.",
        ],
        avoid_when=[
            "A stretch of speech repeats instead of one tone being held: use audio_loop.",
            "You want held tones, dead stretches, cut-offs and clipping in one score: use audio_glitch.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="1 means no agent reply had a held tone; 0 means every agent reply did.",
    )

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        replies = agent_replies(test_case, self.use_speech_detection)
        eligible_turns, events, skipped = agent_glitch_events(
            test_case, self.use_speech_detection
        )
        defects = [
            event.model_copy(
                update={
                    "description": "A tone was held for "
                    f"{event.duration_seconds:.1f}s"
                }
            )
            for event in events
            if event.type == "held_tone"
        ]
        return replies.share(
            eligible_turns,
            defects,
            skipped,
            "a held tone",
        )

    @property
    def __name__(self):
        return "Held Tone"
