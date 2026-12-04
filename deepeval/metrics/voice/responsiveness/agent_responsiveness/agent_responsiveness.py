from typing import List, Optional, Union

from deepeval.config.voice_eval_mode import VoiceEvalModeName
from deepeval.metrics.voice.base_metric import (
    BaseDefectMetric,
    BaseExchangeRollUpMetric,
)
from deepeval.metrics.voice.responsiveness.failed_response.failed_response import (
    FailedResponseMetric,
)
from deepeval.metrics.voice.responsiveness.reprompt.reprompt import (
    RepromptMetric,
)
from deepeval.metrics.voice.responsiveness.silent_reply.silent_reply import (
    SilentReplyMetric,
)
from deepeval.metrics.voice.responsiveness.unexpected_call_end.unexpected_call_end import (
    UnexpectedCallEndMetric,
)
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.models.base_model import (
    DeepEvalBaseAudioDecisionModel,
    DeepEvalBaseSTT,
    DeepEvalBaseSystemOneModel,
)
from deepeval.models.speech_selection import initialize_stt_model


class AgentResponsivenessMetric(BaseExchangeRollUpMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures the share of exchanges in `turns` (a caller line and the assistant reply to it) with no responsiveness failure, combining failed_response, silent_reply, unexpected_call_end and reprompt.",
        use_when=[
            "You want one score for whether the voice agent answered every time it was spoken to.",
            "You want to gate a run on unanswered callers, silent replies, repeated caller lines and calls that ended early, without thresholding each one.",
        ],
        avoid_when=[
            "You need to threshold or track one failure on its own: use failed_response, silent_reply, unexpected_call_end or reprompt.",
            "You want to measure how fast the agent replies rather than whether it replies: use response_latency.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.RESPONSIVENESS,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.HYBRID],
        score_meaning="1 means no exchange was flagged by any of the combined metrics. 0 means every exchange was flagged by at least one.",
    )

    def __init__(
        self,
        *,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        use_speech_detection: bool = True,
        system_one_model: Optional[
            Union[str, DeepEvalBaseSystemOneModel]
        ] = None,
        stt_model: Optional[Union[str, DeepEvalBaseSTT]] = None,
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
            audio_decision_model=audio_decision_model,
            eval_mode=eval_mode,
        )
        self.use_speech_detection = use_speech_detection
        self.system_one_model = system_one_model
        self.stt_model = (
            stt_model
            if stt_model is None or isinstance(stt_model, DeepEvalBaseSTT)
            else initialize_stt_model(stt_model)
        )

    def _parts(self) -> List[BaseDefectMetric]:
        return [
            FailedResponseMetric(
                use_speech_detection=self.use_speech_detection,
                **self._hybrid_options(),
            ),
            SilentReplyMetric(
                use_speech_detection=self.use_speech_detection,
                stt_model=self.stt_model,
                **self._hybrid_options(),
            ),
            UnexpectedCallEndMetric(),
            RepromptMetric(
                use_speech_detection=self.use_speech_detection,
                system_one_model=self.system_one_model,
            ),
        ]

    @property
    def __name__(self):
        return "Agent Responsiveness"
