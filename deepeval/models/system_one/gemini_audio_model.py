import asyncio
from typing import Any, Dict, Optional, Tuple, Union

from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.models.llms.gemini_model import GeminiModel, retry_gemini
from deepeval.models.llms.utils import trim_and_load_json
from deepeval.models.system_one.audio_verdict import (
    AUDIO_DECISION_SYSTEM_PROMPT,
    AudioVerdict,
    noul_questions,
    verdict_answers,
    verdict_prompt,
)
from deepeval.models.system_one.constants import (
    DEFAULT_GEMINI_AUDIO_DECISION_MODEL,
)
from deepeval.models.system_one.schema import (
    ChoiceQuestion,
    NoulQuestion,
    SystemOneAnswers,
)


class GeminiAudioDecisionModel(DeepEvalBaseAudioDecisionModel):
    """Answers yes/no questions about a WAV recording with a Gemini model,
    which says yes or no and how sure it is of that answer."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        service_account_key: Optional[Union[str, Dict[str, str]]] = None,
        use_vertexai: Optional[bool] = None,
    ):
        self.api_key = api_key
        self.project = project
        self.location = location
        self.service_account_key = service_account_key
        self.use_vertexai = use_vertexai
        super().__init__(model or DEFAULT_GEMINI_AUDIO_DECISION_MODEL)

    def load_model(self) -> GeminiModel:
        return GeminiModel(
            model=self.name,
            api_key=self.api_key,
            project=self.project,
            location=self.location,
            service_account_key=self.service_account_key,
            use_vertexai=self.use_vertexai,
        )

    def get_model_name(self, *args, **kwargs) -> str:
        return f"Gemini {self.name}"

    def decide(
        self,
        audio: bytes,
        questions: Dict[str, Union[NoulQuestion, ChoiceQuestion]],
        context: Optional[str] = None,
    ) -> Tuple[SystemOneAnswers, Optional[float]]:
        return verdict_answers(
            questions,
            [
                self._verdict(self._request(audio, question, context))
                for question in noul_questions(questions, type(self).__name__)
            ],
        )

    async def a_decide(
        self,
        audio: bytes,
        questions: Dict[str, Union[NoulQuestion, ChoiceQuestion]],
        context: Optional[str] = None,
    ) -> Tuple[SystemOneAnswers, Optional[float]]:
        return verdict_answers(
            questions,
            await asyncio.gather(
                *(
                    self._a_verdict(self._request(audio, question, context))
                    for question in noul_questions(
                        questions, type(self).__name__
                    )
                )
            ),
        )

    @retry_gemini
    def _verdict(
        self, request: Dict[str, Any]
    ) -> Tuple[AudioVerdict, Optional[float]]:
        client = self.model.load_model()
        return self._parsed(client.models.generate_content(**request))

    @retry_gemini
    async def _a_verdict(
        self, request: Dict[str, Any]
    ) -> Tuple[AudioVerdict, Optional[float]]:
        client = self.model.load_model()
        return self._parsed(await client.aio.models.generate_content(**request))

    def _request(
        self, audio: bytes, question: NoulQuestion, context: Optional[str]
    ) -> Dict[str, Any]:
        types = self.model._module.types
        return {
            "model": self.name,
            "contents": [
                types.Part.from_bytes(data=audio, mime_type="audio/wav"),
                verdict_prompt(question, context),
            ],
            "config": types.GenerateContentConfig(
                system_instruction=AUDIO_DECISION_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=AudioVerdict,
                safety_settings=self.model.model_safety_settings,
                **self.model._temperature_kwargs(),
                **self.model.generation_kwargs,
            ),
        }

    def _parsed(self, response) -> Tuple[AudioVerdict, Optional[float]]:
        verdict = AudioVerdict.model_validate(trim_and_load_json(response.text))
        return verdict, self.model._token_cost(response)
