from typing import List, Optional, Type, Union

from bencheval.config.voice_eval_mode import VoiceEvalModeName
from bencheval.metrics.voice.audio_defects.abrupt_cutoff.abrupt_cutoff import (
    AbruptCutoffMetric,
)
from bencheval.metrics.voice.audio_defects.audio_clipping.audio_clipping import (
    AudioClippingMetric,
)
from bencheval.metrics.voice.audio_defects.dead_stream.dead_stream import (
    DeadStreamMetric,
)
from bencheval.metrics.voice.audio_defects.held_tone.held_tone import (
    HeldToneMetric,
)
from bencheval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseRollUpMetric,
)
from bencheval.models import BenchEvalBaseLLM
from bencheval.models.base_model import (
    BenchEvalBaseAudioDecisionModel,
    BenchEvalBaseSTT,
)
from bencheval.models.speech_selection import initialize_stt_model
from bencheval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from bencheval.templates import make_template_class

AudioGlitchTemplate = make_template_class("AudioGlitchMetric")


class AudioGlitchMetric(BaseRollUpMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of the agent's replies that none of four glitch checks flagged (held tone, dead stream, abrupt cut-off, clipping), read from the audio on assistant `turns` or the call recording in the test case's `audio`.",
        use_when=[
            "Finding sounds in a voice agent's audio that a transcript cannot show, such as a buzz after a sentence or a stream that goes dead mid-reply.",
            "You want one score for glitches inside the agent's replies before looking at each kind.",
        ],
        avoid_when=[
            "You need the score for one glitch only: use held_tone, dead_stream, abrupt_cutoff or audio_clipping.",
            "You also want looping audio, dropouts and silent replies counted: use audio_integrity.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.AUDIO_QUALITY,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC, EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no agent reply had any of the glitches; 0 means every agent reply had at least one.",
    )

    # model, async_mode and evaluation_template are accepted for code written
    # when an LLM wrote this metric's reason; the reason is now fixed text.
    def __init__(
        self,
        threshold: Optional[float] = 0.5,
        model: Optional[Union[str, BenchEvalBaseLLM]] = None,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        audio_decision_model: Optional[BenchEvalBaseAudioDecisionModel] = None,
        eval_mode: Optional[VoiceEvalModeName] = None,
        flaky: bool = False,
        evaluation_template: Type[AudioGlitchTemplate] = AudioGlitchTemplate,
        use_speech_detection: bool = True,
        stt_model: Optional[Union[str, BenchEvalBaseSTT]] = None,
    ):
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
            audio_decision_model=audio_decision_model,
            eval_mode=eval_mode,
        )
        self.use_speech_detection = use_speech_detection
        self.stt_model = (
            stt_model
            if stt_model is None or isinstance(stt_model, BenchEvalBaseSTT)
            else initialize_stt_model(stt_model)
        )

    def _parts(self) -> List[BaseDefectMetric]:
        return [
            HeldToneMetric(),
            DeadStreamMetric(
                use_speech_detection=self.use_speech_detection,
                stt_model=self.stt_model,
                **self._hybrid_options(),
            ),
            AbruptCutoffMetric(
                use_speech_detection=self.use_speech_detection,
                **self._hybrid_options(),
            ),
            AudioClippingMetric(),
        ]

    @property
    def __name__(self):
        return "Audio Glitch"
