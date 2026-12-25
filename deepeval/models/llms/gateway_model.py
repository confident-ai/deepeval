"""Shared base classes for LLM *gateway* providers.

A "gateway" (a.k.a. router / proxy) exposes one unified API that forwards a
user-chosen upstream model to many providers — e.g. OpenRouter, Portkey and
LiteLLM. Unlike the native providers (OpenAI, Anthropic, Gemini, ...), gateways
have no curated per-model capability/pricing table, so:

- cost is resolved from user-supplied pricing first, then from any cost the
  gateway reports back in its response, otherwise it is unknown (``None``);
- capability flags default to "unknown" (``None``) — the concrete upstream model
  decides what is actually supported.

Two layers live here:

``DeepEvalBaseGatewayModel``
    Transport-agnostic contract shared by *all* gateways: the centralized retry
    policy, the standard ``(output, cost)`` return contract, ``EvaluationCost``
    cost accounting and ``get_model_name``.

``DeepEvalOpenAICompatibleModel``
    Adds the concrete OpenAI-Chat-Completions transport (the ``openai`` SDK
    pointed at the gateway's ``base_url``), structured-output handling and the
    ``generate_raw_response`` / ``generate_samples`` helpers. ``OpenRouterModel``
    and ``PortkeyModel`` extend this — they only differ in configuration
    (settings keys, default base URL, auth headers).
"""

import inspect
import warnings
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel, SecretStr

from deepeval.config.settings import get_settings
from deepeval.constants import ProviderSlug
from deepeval.errors import (
    LogProbsUnsupportedError,
    ToolCallingUnsupportedError,
)
from deepeval.models import DeepEvalBaseLLM, LLMToolResponse
from deepeval.models.llms.multimodal import to_openai_content
from deepeval.models.llms.utils import safe_asyncio_run, trim_and_load_json
from deepeval.models.retry_policy import create_retry_decorator, sdk_retries_for
from deepeval.models.utils import EvaluationCost, require_secret_api_key
from deepeval.test_case import Audio


# The most alternatives per token any provider returns.
MAX_TOP_LOGPROBS = 20

_LOGPROBS_HINTS = ("logprobs", "log_probs", "log probabilities")
_SCHEMA_HINTS = (
    "response_format",
    "json_schema",
    "structured output",
    "response schema",
)
_TOOL_HINTS = (
    "tools",
    "tool_choice",
    "tool use",
    "tool calling",
    "function calling",
    "function_call",
)


def _is_bad_request(error: Exception) -> bool:
    """True when the provider refused the request itself, as opposed to a
    network, auth, rate-limit or server failure."""
    if getattr(error, "status_code", None) in (400, 404, 422):
        return True
    names = {cls.__name__ for cls in type(error).__mro__}
    return bool(
        names
        & {
            "BadRequestError",
            "UnsupportedParamsError",
            "UnprocessableEntityError",
        }
    )


def _is_rejected_param(error: Exception, hints: Tuple[str, ...]) -> bool:
    """True when the provider refused a request parameter named by `hints`."""
    if not _is_bad_request(error):
        return False
    message = str(error).lower()
    return any(hint in message for hint in hints)


def _requires_arbitrary_keys(
    json_schema: Any, defs: Optional[Dict] = None
) -> bool:
    """Whether a JSON schema requires an object with arbitrary keys (e.g. a
    `Dict[str, str]` field).

    Strict structured outputs force `additionalProperties: false` on every
    object node, which leaves `{}` as the only valid response for a free-form
    mapping. A union that also accepts another type is left alone so providers
    can still constrain decoding through that branch.
    """
    if not isinstance(json_schema, dict):
        return False
    if defs is None:
        defs = dict(json_schema.get("$defs", {}))
    if "$ref" in json_schema:
        # Popped so a self-referential model is followed at most once.
        target = defs.pop(json_schema["$ref"].rsplit("/", 1)[-1], None)
        return _requires_arbitrary_keys(target, defs)
    options = json_schema.get("anyOf") or json_schema.get("oneOf")
    if options:
        options = [o for o in options if o.get("type") != "null"]
        return bool(options) and all(
            _requires_arbitrary_keys(option, dict(defs)) for option in options
        )
    if json_schema.get("type") == "object":
        properties = json_schema.get("properties")
        if not properties:
            return bool(
                json_schema.get("additionalProperties")
                or json_schema.get("patternProperties")
            )
        return any(
            _requires_arbitrary_keys(value, dict(defs))
            for value in properties.values()
        )
    if json_schema.get("type") == "array":
        return _requires_arbitrary_keys(json_schema.get("items"), defs)
    return False


def _request_timeout_seconds() -> float:
    timeout = float(get_settings().DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS or 0)
    return timeout if timeout > 0 else 30.0


class DeepEvalBaseGatewayModel(DeepEvalBaseLLM):
    """Transport-agnostic base shared by every gateway model.

    Subclasses must:
      - set ``PROVIDER_SLUG`` and ``PROVIDER_LABEL`` (used for retry wiring,
        cost lookup and the human-readable model name);
      - implement ``load_model`` (inherited abstract from ``DeepEvalBaseLLM``);
      - implement ``_generate`` / ``_a_generate``, returning ``(output, cost)``.

    The public ``generate`` / ``a_generate`` wrap those implementations with the
    centralized retry decorator so retries are consistent across all gateways.
    """

    PROVIDER_SLUG: ProviderSlug
    PROVIDER_LABEL: str = "Gateway"
    cost_per_input_token: Optional[float] = None
    cost_per_output_token: Optional[float] = None
    # None means unknown: the request is attempted and the answer remembered.
    _log_probs_supported: Optional[bool] = None
    _tool_calling_supported: Optional[bool] = None

    def __init__(self, model: Optional[str] = None, *args, **kwargs):
        # Build the retry decorator once per instance from the provider slug.
        # `dynamic_*` components inside read settings at call time, so a single
        # decorator honours runtime config changes.
        self._retry = create_retry_decorator(self.PROVIDER_SLUG)
        super().__init__(model, *args, **kwargs)

    ###############################################
    # Retry helpers
    ###############################################

    def _run(self, fn, *args, **kwargs):
        """Run a sync implementation under the centralized retry policy."""
        return self._retry(fn)(*args, **kwargs)

    async def _arun(self, fn, *args, **kwargs):
        """Run an async implementation under the centralized retry policy."""
        return await self._retry(fn)(*args, **kwargs)

    ###############################################
    # Public generate contract
    ###############################################

    def generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], Optional[float]]:
        return self._run(self._generate, prompt, schema, audio)

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], Optional[float]]:
        return await self._arun(self._a_generate, prompt, schema, audio)

    def _generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], Optional[float]]:
        raise NotImplementedError

    async def _a_generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], Optional[float]]:
        raise NotImplementedError

    ###############################################
    # Raw response (logprob-based metrics)
    ###############################################

    def generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Any, Optional[float]]:
        self._require_log_probs()
        try:
            return self._run(
                self._generate_raw_response,
                prompt,
                self._cap_top_logprobs(top_logprobs),
                audio,
            )
        except Exception as e:
            self._raise_if_log_probs_rejected(e)
            raise

    async def a_generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Any, Optional[float]]:
        self._require_log_probs()
        try:
            return await self._arun(
                self._a_generate_raw_response,
                prompt,
                self._cap_top_logprobs(top_logprobs),
                audio,
            )
        except Exception as e:
            self._raise_if_log_probs_rejected(e)
            raise

    def _generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Any, Optional[float]]:
        raise LogProbsUnsupportedError(
            f"{type(self).__name__} does not return log probabilities."
        )

    async def _a_generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Any, Optional[float]]:
        raise LogProbsUnsupportedError(
            f"{type(self).__name__} does not return log probabilities."
        )

    def supports_log_probs(self) -> Optional[bool]:
        return self._log_probs_supported

    def _require_log_probs(self) -> None:
        if self.supports_log_probs() is False:
            raise LogProbsUnsupportedError(
                f"Model `{self.name}` does not return log probabilities."
            )

    @staticmethod
    def _cap_top_logprobs(top_logprobs: int) -> int:
        return min(top_logprobs, MAX_TOP_LOGPROBS)

    def _raise_if_log_probs_rejected(self, error: Exception) -> None:
        """Turn an upstream "logprobs is not supported" rejection into
        `LogProbsUnsupportedError` and remember it, so later calls skip the
        request instead of paying for another rejection."""
        if not _is_rejected_param(error, _LOGPROBS_HINTS):
            return
        self._log_probs_supported = False
        raise LogProbsUnsupportedError(
            f"Model `{self.name}` rejected the log probabilities request: "
            f"{error}"
        ) from error

    ###############################################
    # Tool calling
    ###############################################

    def generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> Tuple[LLMToolResponse, Optional[float]]:
        self._require_tool_calling()
        try:
            return self._run(
                self._generate_with_tools, messages, tools, tool_choice
            )
        except Exception as e:
            self._raise_if_tools_rejected(e)
            raise

    async def a_generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> Tuple[LLMToolResponse, Optional[float]]:
        self._require_tool_calling()
        try:
            return await self._arun(
                self._a_generate_with_tools, messages, tools, tool_choice
            )
        except Exception as e:
            self._raise_if_tools_rejected(e)
            raise

    def _generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> Tuple[LLMToolResponse, Optional[float]]:
        raise ToolCallingUnsupportedError(
            f"{type(self).__name__} does not call tools natively."
        )

    async def _a_generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> Tuple[LLMToolResponse, Optional[float]]:
        raise ToolCallingUnsupportedError(
            f"{type(self).__name__} does not call tools natively."
        )

    def supports_tool_calling(self) -> Optional[bool]:
        return self._tool_calling_supported

    def _require_tool_calling(self) -> None:
        if self.supports_tool_calling() is False:
            raise ToolCallingUnsupportedError(
                f"Model `{self.name}` does not call tools natively."
            )

    def _raise_if_tools_rejected(self, error: Exception) -> None:
        """Turn an upstream "tools are not supported" rejection into
        `ToolCallingUnsupportedError` and remember it, as
        `_raise_if_log_probs_rejected` does for log probabilities."""
        if not _is_rejected_param(error, _TOOL_HINTS):
            return
        self._tool_calling_supported = False
        raise ToolCallingUnsupportedError(
            f"Model `{self.name}` rejected the tool-calling request: {error}"
        ) from error

    ###############################################
    # Cost
    ###############################################

    def calculate_cost(
        self,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        response=None,
    ) -> Optional[EvaluationCost]:
        if (
            self.cost_per_input_token is not None
            and self.cost_per_output_token is not None
        ):
            in_tokens = input_tokens or 0
            out_tokens = output_tokens or 0
            return EvaluationCost(
                in_tokens * self.cost_per_input_token
                + out_tokens * self.cost_per_output_token,
                input_tokens,
                output_tokens,
            )

        reported = self._extract_response_cost(response)
        if reported is None:
            reported = self._estimate_response_cost(response)
        if reported is not None:
            return EvaluationCost(reported, input_tokens, output_tokens)

        return None

    def _estimate_response_cost(self, response) -> Optional[float]:
        """Price a response the gateway did not price itself. Unknown here."""
        return None

    @staticmethod
    def _extract_response_cost(response) -> Optional[float]:
        if response is None:
            return None
        candidates = (
            getattr(getattr(response, "usage", None), "cost", None),
            getattr(response, "cost", None),
        )
        for candidate in candidates:
            if candidate is not None:
                try:
                    return float(candidate)
                except (ValueError, TypeError):
                    continue
        return None

    ###############################################
    # Model identity
    ###############################################

    def get_model_name(self) -> str:
        return f"{self.name} ({self.PROVIDER_LABEL})"


class DeepEvalOpenAICompatibleModel(DeepEvalBaseGatewayModel):
    """Base for gateways reachable through the OpenAI Chat Completions API.

    Concrete subclasses (OpenRouter, Portkey) parse their own configuration in
    ``__init__`` and set the following instance attributes before calling
    ``super().__init__(model)``:

      - ``self.api_key``: ``SecretStr`` | ``None``
      - ``self.base_url``: ``str``
      - ``self.temperature``: ``float``
      - ``self.generation_kwargs``: ``dict`` (forwarded to ``create(...)``)
      - ``self.kwargs``: ``dict`` (forwarded to the OpenAI client constructor)

    They may also override ``API_KEY_ENV_VAR`` / ``API_KEY_PARAM_HINT`` (used in
    the missing-key error message) and ``_client_extra_kwargs`` (e.g. to inject
    provider-specific default headers).
    """

    API_KEY_ENV_VAR: str = "API_KEY"
    API_KEY_PARAM_HINT: str = "api_key"

    ###############################################
    # Generate (structured-output aware)
    ###############################################

    def _generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], Optional[float]]:
        # Reuse the async path so structured-output handling lives in one place.
        return safe_asyncio_run(self._a_generate(prompt, schema, audio))

    async def _a_generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], Optional[float]]:
        client = self.load_model(async_mode=True)
        messages = self._build_messages(prompt, audio)

        if schema:
            # Try the gateway's native JSON-Schema structured output first,
            # unless the schema requires arbitrary object keys (e.g.
            # `Dict[str, str]` in KnowledgeRetentionMetric), where
            # `additionalProperties: false` under `strict: true` leaves `{}` as
            # the only valid output.
            try:
                json_schema = schema.model_json_schema()
                if not _requires_arbitrary_keys(json_schema):
                    completion = await client.chat.completions.create(
                        model=self.name,
                        messages=messages,
                        response_format=self._schema_response_format(
                            schema, json_schema=json_schema
                        ),
                        temperature=self.temperature,
                        **self.generation_kwargs,
                    )
                    json_output = trim_and_load_json(
                        completion.choices[0].message.content
                    )
                    cost = self.calculate_cost(
                        completion.usage.prompt_tokens,
                        completion.usage.completion_tokens,
                        response=completion,
                    )
                    return schema.model_validate(json_output), cost
            except Exception as e:
                warnings.warn(
                    f"Structured outputs not supported for model '{self.name}'. "
                    f"Falling back to regular generation with JSON parsing. "
                    f"Error: {str(e)}",
                    UserWarning,
                    stacklevel=3,
                )

        completion = await client.chat.completions.create(
            model=self.name,
            messages=messages,
            temperature=self.temperature,
            **self.generation_kwargs,
        )
        output = completion.choices[0].message.content
        cost = self.calculate_cost(
            completion.usage.prompt_tokens,
            completion.usage.completion_tokens,
            response=completion,
        )
        if schema:
            return schema.model_validate(trim_and_load_json(output)), cost
        return output, cost

    ###############################################
    # Raw response + samples (logprob-based metrics)
    ###############################################

    def _generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[object, Optional[float]]:
        client = self.load_model(async_mode=False)
        completion = client.chat.completions.create(
            model=self.name,
            messages=self._build_messages(prompt, audio),
            temperature=self.temperature,
            logprobs=True,
            top_logprobs=top_logprobs,
            **self.generation_kwargs,
        )
        cost = self.calculate_cost(
            completion.usage.prompt_tokens,
            completion.usage.completion_tokens,
            response=completion,
        )
        return completion, cost

    async def _a_generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[object, Optional[float]]:
        client = self.load_model(async_mode=True)
        completion = await client.chat.completions.create(
            model=self.name,
            messages=self._build_messages(prompt, audio),
            temperature=self.temperature,
            logprobs=True,
            top_logprobs=top_logprobs,
            **self.generation_kwargs,
        )
        cost = self.calculate_cost(
            completion.usage.prompt_tokens,
            completion.usage.completion_tokens,
            response=completion,
        )
        return completion, cost

    def generate_samples(
        self,
        prompt: str,
        n: int,
        temperature: float,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[List[str], Optional[float]]:
        return self._run(self._generate_samples, prompt, n, temperature, audio)

    def _generate_samples(
        self,
        prompt: str,
        n: int,
        temperature: float,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[List[str], Optional[float]]:
        client = self.load_model(async_mode=False)
        response = client.chat.completions.create(
            model=self.name,
            messages=self._build_messages(prompt, audio),
            n=n,
            temperature=temperature,
            **self.generation_kwargs,
        )
        completions = [choice.message.content for choice in response.choices]
        cost = self.calculate_cost(
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response=response,
        )
        return completions, cost

    ###############################################
    # Capabilities
    ###############################################

    def supports_multimodal(self) -> bool:
        # The OpenAI content-array format we emit carries images, so multimodal
        # is available whenever the chosen upstream model supports it.
        return True

    ###############################################
    # Message + schema helpers
    ###############################################

    def _build_messages(
        self, prompt: str, audio: Optional[List[Audio]] = None
    ) -> List[Dict]:
        content = to_openai_content(prompt, audio, text_only_as_string=True)
        return [{"role": "user", "content": content}]

    @staticmethod
    def _set_additional_properties_false(node: Any) -> Any:
        """Force `additionalProperties: false` on every object node.

        The response_format is always sent with `strict: true`, and strict mode
        requires `additionalProperties: false` on *every* object in the schema.
        Nested pydantic models are emitted under `$defs`, so this must recurse.

        The flag is OVERWRITTEN, not defaulted: a schema that explicitly sets
        `additionalProperties: true` (e.g. a pydantic model with
        `extra="allow"`) is rejected under strict mode — the provider requires
        the value to be false, not merely present. `extra="allow"` cannot be
        honored in strict structured output, so we force the schema closed to
        keep it valid rather than emit a request the provider will 400.
        """
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for value in node.values():
                DeepEvalOpenAICompatibleModel._set_additional_properties_false(
                    value
                )
        elif isinstance(node, list):
            for value in node:
                DeepEvalOpenAICompatibleModel._set_additional_properties_false(
                    value
                )
        return node

    @staticmethod
    def _schema_response_format(
        schema: Union[Type[BaseModel], BaseModel],
        *,
        json_schema: Optional[Dict] = None,
    ) -> Dict:
        if json_schema is None:
            json_schema = schema.model_json_schema()
        schema_name = (
            schema.__name__
            if inspect.isclass(schema)
            else schema.__class__.__name__
        )
        json_schema = (
            DeepEvalOpenAICompatibleModel._set_additional_properties_false(
                json_schema
            )
        )
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": json_schema,
            },
        }

    ###############################################
    # OpenAI client construction
    ###############################################

    def load_model(self, async_mode: bool = False):
        return self._build_client(AsyncOpenAI if async_mode else OpenAI)

    def _client_kwargs(self) -> Dict:
        kwargs = dict(self.kwargs or {})
        if not sdk_retries_for(self.PROVIDER_SLUG):
            kwargs["max_retries"] = 0
        if not kwargs.get("timeout"):
            kwargs["timeout"] = _request_timeout_seconds()
        return kwargs

    def _client_extra_kwargs(self) -> Dict:
        """Hook for provider-specific client kwargs (e.g. default headers)."""
        return {}

    def _build_client(self, cls):
        api_key = require_secret_api_key(
            self.api_key,
            provider_label=self.PROVIDER_LABEL,
            env_var_name=self.API_KEY_ENV_VAR,
            param_hint=self.API_KEY_PARAM_HINT,
        )

        kw = dict(
            api_key=api_key,
            base_url=self.base_url,
            **self._client_kwargs(),
        )
        kw.update(self._client_extra_kwargs())
        try:
            return cls(**kw)
        except TypeError as e:
            # Older OpenAI SDKs may not accept max_retries; drop it and retry once.
            if "max_retries" in str(e):
                kw.pop("max_retries", None)
                return cls(**kw)
            raise
