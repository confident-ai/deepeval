import asyncio
from typing import Any, Dict, List, Optional, Tuple, Union

from openai.types.chat.chat_completion import ChatCompletion

from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.models.llms.multimodal import to_openai_content
from deepeval.models.llms.openai_model import OpenAIModel, retry_openai
from deepeval.models.llms.utils import trim_and_load_json
from deepeval.models.system_one.audio_verdict import (
    AUDIO_DECISION_SYSTEM_PROMPT,
    AudioVerdict,
    noul_questions,
    verdict_answers,
    verdict_prompt,
)
from deepeval.models.system_one.constants import (
    DEFAULT_OPENAI_AUDIO_DECISION_MODEL,
)
from deepeval.models.system_one.schema import (
    ChoiceQuestion,
    NoulQuestion,
    SystemOneAnswers,
)
from deepeval.models.utils import prompt_audio_tokens
from deepeval.test_case import Audio


class OpenAIAudioDecisionModel(DeepEvalBaseAudioDecisionModel):
    """Answers yes/no questions about a WAV recording with an OpenAI audio
    model, which says yes or no and how sure it is of that answer."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url
        super().__init__(model or DEFAULT_OPENAI_AUDIO_DECISION_MODEL)

    def load_model(self) -> OpenAIModel:
        return OpenAIModel(
            model=self.name, api_key=self.api_key, base_url=self.base_url
        )

    def get_model_name(self, *args, **kwargs) -> str:
        return f"OpenAI {self.name}"

    def decide(
        self,
        audio: bytes,
        questions: Dict[str, Union[NoulQuestion, ChoiceQuestion]],
        context: Optional[str] = None,
    ) -> Tuple[SystemOneAnswers, Optional[float]]:
        clip = _clip(audio)
        return verdict_answers(
            questions,
            [
                self._verdict(_messages(question, context, clip))
                for question in noul_questions(questions, type(self).__name__)
            ],
        )

    async def a_decide(
        self,
        audio: bytes,
        questions: Dict[str, Union[NoulQuestion, ChoiceQuestion]],
        context: Optional[str] = None,
    ) -> Tuple[SystemOneAnswers, Optional[float]]:
        clip = _clip(audio)
        return verdict_answers(
            questions,
            await asyncio.gather(
                *(
                    self._a_verdict(_messages(question, context, clip))
                    for question in noul_questions(
                        questions, type(self).__name__
                    )
                )
            ),
        )

    @retry_openai
    def _verdict(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[AudioVerdict, Optional[float]]:
        client = self.model.load_model(async_mode=False)
        return self._parsed(
            client.chat.completions.create(**self._request(messages))
        )

    @retry_openai
    async def _a_verdict(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[AudioVerdict, Optional[float]]:
        client = self.model.load_model(async_mode=True)
        return self._parsed(
            await client.chat.completions.create(**self._request(messages))
        )

    def _request(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "model": self.name,
            "messages": messages,
            "modalities": ["text"],
            **self.model._temperature_kwargs(),
            **self.model.generation_kwargs,
        }

    def _parsed(
        self, completion: ChatCompletion
    ) -> Tuple[AudioVerdict, Optional[float]]:
        usage = completion.usage
        cost = self.model.calculate_cost(
            usage.prompt_tokens,
            usage.completion_tokens,
            prompt_audio_tokens(usage),
        )
        verdict = AudioVerdict.model_validate(
            trim_and_load_json(completion.choices[0].message.content)
        )
        return verdict, cost


def _clip(audio: bytes) -> List[Audio]:
    return [Audio.from_bytes(audio, "audio/wav")]


def _messages(
    question: NoulQuestion, context: Optional[str], clip: List[Audio]
) -> List[Dict[str, Any]]:
    content = to_openai_content(verdict_prompt(question, context), clip)
    return [
        {"role": "system", "content": AUDIO_DECISION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": sorted(
                content, key=lambda part: part["type"] != "input_audio"
            ),
        },
    ]
