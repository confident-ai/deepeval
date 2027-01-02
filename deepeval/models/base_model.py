import asyncio
import inspect
from abc import ABC, abstractmethod
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterable,
    Dict,
    Optional,
    List,
    Tuple,
    Union,
    TYPE_CHECKING,
)
from deepeval.errors import (
    LogProbsUnsupportedError,
    ToolCallingUnsupportedError,
)
from deepeval.models.utils import parse_model_name
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from deepeval.test_case import Audio, AudioChunk
    from deepeval.models.system_one.schema import (
        ChoiceAnswer,
        ChoiceQuestion,
        NoulAnswer,
        NoulQuestion,
        ScoreAnswer,
        ScoreQuestion,
        SystemOneAnswers,
        SystemOneQuestion,
    )


@dataclass
class DeepEvalModelData:
    supports_log_probs: Optional[bool] = None
    max_log_probs: Optional[int] = None
    supports_multimodal: Optional[bool] = None
    supports_audio: Optional[bool] = None
    # True for models that reject any request without audio in it.
    requires_audio: Optional[bool] = None
    supports_structured_outputs: Optional[bool] = None
    supports_json: Optional[bool] = None
    input_price: Optional[float] = None
    # Per-token price of audio input, which providers bill apart from text.
    audio_input_price: Optional[float] = None
    output_price: Optional[float] = None
    supports_temperature: Optional[bool] = True
    # True only when the provider lets us turn thinking on and off per request.
    # Models that always think (and models that never do) leave this unset.
    supports_thinking: Optional[bool] = None


@dataclass
class LLMToolCall:
    """One tool call the model asked for. `arguments` is the JSON string the
    model wrote, unparsed, so the caller decides what to do when it is not
    valid JSON."""

    id: str
    name: str
    arguments: str


@dataclass
class LLMToolResponse:
    """A model's reply in a tool-calling exchange.

    `message` is the assistant message to append to the conversation before
    the tool results, in the OpenAI chat format the model was called with."""

    message: Dict[str, Any]
    content: Optional[str] = None
    tool_calls: List[LLMToolCall] = field(default_factory=list)


class DeepEvalBaseModel(ABC):
    def __init__(self, model_name: Optional[str] = None, *args, **kwargs):
        self.model_name = model_name
        self.model = self.load_model(*args, **kwargs)

    @abstractmethod
    def load_model(self, *args, **kwargs) -> "DeepEvalBaseModel":
        """Loads a model, that will be responsible for scoring.

        Returns:
            A model object
        """
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(*args, **kwargs)

    @abstractmethod
    def _call(self, *args, **kwargs):
        """Runs the model to score / output the model predictions.

        Returns:
            A score or a list of results.
        """
        pass


class DeepEvalBaseLLM(ABC):
    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        self.name = parse_model_name(model)
        self.model = self.load_model()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        from deepeval.tracing.internal import observe_methods

        observe_methods(
            cls,
            span_type="llm",
            allowed_methods=[
                "generate",
                "a_generate",
                "generate_raw_response",
                "a_generate_raw_response",
                "batch_generate",
                "generate_samples",
            ],
            suppress_confident_trace=True,
        )

    @abstractmethod
    def load_model(self, *args, **kwargs) -> "DeepEvalBaseLLM":
        """Loads a model, that will be responsible for scoring.

        Returns:
            A model object
        """
        pass

    @abstractmethod
    def generate(self, *args, **kwargs) -> str:
        """Runs the model to output LLM response.

        Returns:
            A string.
        """
        pass

    @abstractmethod
    async def a_generate(self, *args, **kwargs) -> str:
        """Runs the model to output LLM response.

        Returns:
            A string.
        """
        pass

    @abstractmethod
    def get_model_name(self, *args, **kwargs) -> str:
        return self.name

    def batch_generate(self, *args, **kwargs) -> List[str]:
        """Runs the model to output LLM responses.

        Returns:
            A list of strings.
        """
        raise NotImplementedError(
            "batch_generate is not implemented for this model"
        )

    def generate_raw_response(self, *args, **kwargs) -> Tuple[Any, Any]:
        """Returns `(response, cost)` where `response` has the OpenAI chat
        completion shape, including `choices[0].logprobs`. Override it to give
        `GEval` probability-weighted scores; models that cannot return log
        probabilities leave it as is.
        """
        raise LogProbsUnsupportedError(
            f"{type(self).__name__} does not return log probabilities."
        )

    async def a_generate_raw_response(self, *args, **kwargs) -> Tuple[Any, Any]:
        raise LogProbsUnsupportedError(
            f"{type(self).__name__} does not return log probabilities."
        )

    def generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> Tuple[LLMToolResponse, Optional[float]]:
        """Returns `(response, cost)` for one turn of a tool-calling exchange.
        `messages`, `tools` and `tool_choice` use the OpenAI chat format.
        Override it, with `supports_tool_calling`, on models that can call
        tools natively."""
        raise ToolCallingUnsupportedError(
            f"{type(self).__name__} does not call tools natively."
        )

    async def a_generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> Tuple[LLMToolResponse, Optional[float]]:
        raise ToolCallingUnsupportedError(
            f"{type(self).__name__} does not call tools natively."
        )

    # Capabilities
    def supports_log_probs(self) -> Union[bool, None]:
        return None

    def supports_temperature(self) -> Union[bool, None]:
        return None

    def supports_multimodal(self) -> Union[bool, None]:
        return None

    def supports_audio(self) -> Union[bool, None]:
        return None

    def requires_audio(self) -> Union[bool, None]:
        return None

    def supports_structured_outputs(self) -> Union[bool, None]:
        return None

    def supports_json_mode(self) -> Union[bool, None]:
        return None

    def supports_tool_calling(self) -> Union[bool, None]:
        return None

    def generate_with_schema(self, *args, schema=None, **kwargs):
        if schema is not None and self._accepts_schema():
            return self.generate(*args, schema=schema, **kwargs)
        return self.generate(*args, **kwargs)

    def _accepts_schema(self, async_: bool = False) -> bool:
        """Whether the generate method takes a ``schema`` argument.

        Asking the signature instead of catching TypeError: a provider that does
        accept ``schema`` but raises TypeError inside its own code would otherwise
        be mistaken for one that does not, and the caller's schema would be
        silently dropped on the retry.
        """
        target = self.a_generate if async_ else self.generate
        parameters = inspect.signature(target).parameters
        if "schema" in parameters:
            return True
        return any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )

    async def a_generate_with_schema(self, *args, schema=None, **kwargs):
        if schema is not None and self._accepts_schema(async_=True):
            return await self.a_generate(*args, schema=schema, **kwargs)
        return await self.a_generate(*args, **kwargs)


class DeepEvalBaseSystemOneModel(ABC):
    """A model that answers typed questions about a `state` with calibrated
    probabilities instead of generating text. Metrics use it for the decision
    step only; extraction and reasons stay on the LLM."""

    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        self.name = parse_model_name(model)
        self.model = self.load_model()

    @abstractmethod
    def load_model(self, *args, **kwargs) -> Any:
        pass

    @abstractmethod
    def decide(
        self,
        state: Any,
        questions: Dict[str, "SystemOneQuestion"],
    ) -> Tuple["SystemOneAnswers", Optional[float]]:
        pass

    @abstractmethod
    async def a_decide(
        self,
        state: Any,
        questions: Dict[str, "SystemOneQuestion"],
    ) -> Tuple["SystemOneAnswers", Optional[float]]:
        pass

    @abstractmethod
    def get_model_name(self, *args, **kwargs) -> str:
        return self.name

    def noul(
        self, state: Any, questions: Dict[str, "NoulQuestion"]
    ) -> Tuple[Dict[str, "NoulAnswer"], Optional[float]]:
        answers, cost = self.decide(state, questions)
        return answers.nouls, cost

    async def a_noul(
        self, state: Any, questions: Dict[str, "NoulQuestion"]
    ) -> Tuple[Dict[str, "NoulAnswer"], Optional[float]]:
        answers, cost = await self.a_decide(state, questions)
        return answers.nouls, cost

    def choice(
        self, state: Any, questions: Dict[str, "ChoiceQuestion"]
    ) -> Tuple[Dict[str, "ChoiceAnswer"], Optional[float]]:
        answers, cost = self.decide(state, questions)
        return answers.choices, cost

    async def a_choice(
        self, state: Any, questions: Dict[str, "ChoiceQuestion"]
    ) -> Tuple[Dict[str, "ChoiceAnswer"], Optional[float]]:
        answers, cost = await self.a_decide(state, questions)
        return answers.choices, cost

    def score(
        self, state: Any, questions: Dict[str, "ScoreQuestion"]
    ) -> Tuple[Dict[str, "ScoreAnswer"], Optional[float]]:
        answers, cost = self.decide(state, questions)
        return answers.scores, cost

    async def a_score(
        self, state: Any, questions: Dict[str, "ScoreQuestion"]
    ) -> Tuple[Dict[str, "ScoreAnswer"], Optional[float]]:
        answers, cost = await self.a_decide(state, questions)
        return answers.scores, cost


class DeepEvalBaseAudioDecisionModel(ABC):
    """A model that answers yes/no and pick-one questions about a recording,
    with probabilities instead of generated text."""

    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        self.name = parse_model_name(model)
        self.model = self.load_model()

    @abstractmethod
    def load_model(self, *args, **kwargs) -> Any:
        pass

    @abstractmethod
    def decide(
        self,
        audio: bytes,
        questions: Dict[str, Union["NoulQuestion", "ChoiceQuestion"]],
        context: Optional[str] = None,
    ) -> Tuple["SystemOneAnswers", Optional[float]]:
        pass

    async def a_decide(
        self,
        audio: bytes,
        questions: Dict[str, Union["NoulQuestion", "ChoiceQuestion"]],
        context: Optional[str] = None,
    ) -> Tuple["SystemOneAnswers", Optional[float]]:
        return await asyncio.to_thread(self.decide, audio, questions, context)

    @abstractmethod
    def get_model_name(self, *args, **kwargs) -> str:
        return self.name


class DeepEvalBaseTTS(ABC):
    # Sample rate of the audio this model produces. Connectors carrying
    # synthesized speech have to know it to resample the uplink, so it is
    # declared here rather than left for each implementation to invent.
    sample_rate: int = 24000

    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        self.name = parse_model_name(model)
        self.model = self.load_model()

    @abstractmethod
    def load_model(self, *args, **kwargs) -> "DeepEvalBaseTTS":
        """Loads the text-to-speech client.

        Returns:
            A model/client object.
        """
        pass

    @abstractmethod
    def synthesize(
        self, text: str, *args, voice: Optional[str] = None, **kwargs
    ) -> Tuple["Audio", Optional[float]]:
        """Synthesizes text into speech.

        Returns:
            A tuple of (Audio, cost).
        """
        pass

    @abstractmethod
    async def a_synthesize(
        self, text: str, *args, voice: Optional[str] = None, **kwargs
    ) -> Tuple["Audio", Optional[float]]:
        """Synthesizes text into speech asynchronously.

        Returns:
            A tuple of (Audio, cost).
        """
        pass

    async def a_synthesize_stream(
        self, text: str, *args, voice: Optional[str] = None, **kwargs
    ) -> AsyncGenerator["AudioChunk", None]:
        raise NotImplementedError(
            f"{type(self).__name__} does not support streaming synthesis."
        )
        yield  # unreachable; makes this a valid async generator

    def synthesis_cost(self, text: str) -> Optional[float]:
        """What synthesizing `text` costs.

        A stream yields audio, not a cost, so callers that stream have no other
        way to account for the spend. Speech is priced on the text going in, so
        this can be answered without synthesizing anything.
        """
        return None

    def supports_streaming(self) -> bool:
        return False

    @abstractmethod
    def get_model_name(self, *args, **kwargs) -> str:
        return self.name


class DeepEvalBaseSTT(ABC):
    # Silence to append before transcribing speech that was cut off mid-word,
    # as when a barge-in stops a voice agent. Autoregressive transcribers read a
    # clip ending mid-syllable as an unfinished utterance and complete the word,
    # inventing speech the caller never heard; a short tail of silence presents
    # the clip as whole. How much is needed is a property of the transcriber,
    # and models that do not guess at all (CTC architectures, for one) want
    # none — leaving this at zero means the audio is transcribed untouched.
    truncated_audio_pad_seconds: float = 0.0

    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        self.name = parse_model_name(model)
        self.model = self.load_model()

    @abstractmethod
    def load_model(self, *args, **kwargs) -> "DeepEvalBaseSTT":
        """Loads the speech-to-text client.

        Returns:
            A model/client object.
        """
        pass

    @abstractmethod
    def transcribe(
        self, audio: "Audio", *args, **kwargs
    ) -> Tuple[str, Optional[float]]:
        """Transcribes speech into text.

        Returns:
            A tuple of (transcript, cost).
        """
        pass

    @abstractmethod
    async def a_transcribe(
        self, audio: "Audio", *args, **kwargs
    ) -> Tuple[str, Optional[float]]:
        """Transcribes speech into text asynchronously.

        Implementations that accept a `language` keyword should treat
        `language="auto"` as a request to detect the language per utterance,
        overriding any language the model was configured with.

        Returns:
            A tuple of (transcript, cost).
        """
        pass

    async def a_transcribe_stream(
        self, audio_stream: AsyncIterable["AudioChunk"], *args, **kwargs
    ) -> AsyncGenerator[str, None]:
        raise NotImplementedError(
            f"{type(self).__name__} does not support streaming transcription."
        )
        yield  # unreachable; makes this a valid async generator

    def supports_streaming(self) -> bool:
        return False

    @abstractmethod
    def get_model_name(self, *args, **kwargs) -> str:
        return self.name


class DeepEvalBaseEmbeddingModel(ABC):
    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        self.name = parse_model_name(model)
        self.model = self.load_model()

    @abstractmethod
    def load_model(self, *args, **kwargs) -> "DeepEvalBaseEmbeddingModel":
        """Loads a model, that will be responsible for generating text embeddings.

        Returns:
            A model object
        """
        pass

    @abstractmethod
    def embed_text(self, *args, **kwargs) -> List[float]:
        """Runs the model to generate text embeddings.

        Returns:
            A list of float.
        """
        pass

    @abstractmethod
    async def a_embed_text(self, *args, **kwargs) -> List[float]:
        """Runs the model to generate text embeddings.

        Returns:
            A list of list of float.
        """
        pass

    @abstractmethod
    def embed_texts(self, *args, **kwargs) -> List[List[float]]:
        """Runs the model to generate list of text embeddings.

        Returns:
            A list of float.
        """
        pass

    @abstractmethod
    async def a_embed_texts(self, *args, **kwargs) -> List[List[float]]:
        """Runs the model to generate list of text embeddings.

        Returns:
            A list of list of float.
        """
        pass

    @abstractmethod
    def get_model_name(self, *args, **kwargs) -> str:
        return self.name
