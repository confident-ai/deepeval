import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple
from pydantic import SecretStr

from deepeval.errors import DeepEvalError

if TYPE_CHECKING:
    from deepeval.models.base_model import DeepEvalModelData

logger = logging.getLogger(__name__)


class EvaluationCost(float):
    """A generation cost (USD) that also carries the input/output token counts
    that produced it.

    It subclasses ``float``, so it behaves exactly like the plain cost float for
    every existing call site (``output, cost = model.generate(...)``,
    ``metric._accrue_cost(cost)``, arithmetic, comparisons). New code can read
    ``cost.input_tokens`` / ``cost.output_tokens`` to surface token usage
    e.g. for metric-run token visibility, without changing any return
    signatures. Token data rides along the returned value, so it stays correct
    under concurrent async fan-out (no shared model-instance state).

    Providers that have not yet been updated simply return a plain ``float``;
    readers fall back to ``None`` tokens via ``getattr(cost, "input_tokens",
    None)``, so adoption can be incremental.
    """

    input_tokens: Optional[int]
    output_tokens: Optional[int]

    def __new__(
        cls,
        value: Optional[float],
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
    ) -> "EvaluationCost":
        obj = super().__new__(cls, value if value is not None else 0.0)
        obj.value = value
        obj.input_tokens = input_tokens
        obj.output_tokens = output_tokens
        return obj


def token_cost(
    model_data: "DeepEvalModelData",
    input_tokens: int,
    output_tokens: int,
    audio_input_tokens: int = 0,
) -> Optional[EvaluationCost]:
    if model_data.input_price and model_data.output_price:
        if audio_input_tokens and model_data.audio_input_price is None:
            return EvaluationCost(None, input_tokens, output_tokens)
        text_input_tokens = input_tokens - audio_input_tokens
        input_cost = text_input_tokens * model_data.input_price
        if audio_input_tokens:
            input_cost += audio_input_tokens * model_data.audio_input_price
        output_cost = output_tokens * model_data.output_price
        return EvaluationCost(
            input_cost + output_cost, input_tokens, output_tokens
        )
    return None


def chat_completion_cost(
    completion: Any,
    calculate_cost: Callable[[int, int, int], Optional[EvaluationCost]],
) -> Optional[EvaluationCost]:
    usage = getattr(completion, "usage", None)
    input_tokens = getattr(usage, "prompt_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    if input_tokens is None and output_tokens is None:
        return None
    if input_tokens is None or output_tokens is None:
        return EvaluationCost(None, input_tokens, output_tokens)
    return calculate_cost(
        input_tokens, output_tokens, prompt_audio_tokens(usage)
    )


def prompt_audio_tokens(usage: Any) -> int:
    details = getattr(usage, "prompt_tokens_details", None)
    audio_tokens = getattr(details, "audio_tokens", None)
    return audio_tokens if isinstance(audio_tokens, int) else 0


def parse_model_name(model_name: Optional[str] = None) -> Optional[str]:
    """Extract base model name from provider-prefixed format.

    This function is useful for extracting the actual model name from a
    provider-prefixed format which is used by some proxies like LiteLLM.
    LiteLLM is designed to work with many different LLM providers (OpenAI, Anthropic,
    Cohere, etc.). To tell it which provider's API to call, you prepend the provider
    name to the model ID, in the form "<provider>/<model>". So openai/gpt-4.1-mini
    literally means "OpenAI's GPT-4.1 Mini via the OpenAI chat completions endpoint."

    Args:
        model_name: Original model identifier, potentially in
            "<provider>/<model>" format

    Returns:
        The model name without provider prefix

    Examples:
        parse_model_name("openai/gpt-4o") -> "gpt-4o"
        parse_model_name("gpt-4o") -> "gpt-4o"
    """
    if model_name is None:
        return None

    # if "/" in model_name:
    #     _, parsed_model_name = model_name.split("/", 1)
    #     return parsed_model_name
    return model_name


# Model-name prefixes that identify a provider when no "<provider>/" is given.
_PROVIDER_NAME_PREFIXES = (
    ("claude", "anthropic"),
    ("gemini", "gemini"),
    ("grok", "xai"),
    ("deepseek", "deepseek"),
    ("moonshot", "moonshot"),
    ("kimi", "moonshot"),
    ("gpt-", "openai"),
    ("chatgpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
)


def infer_provider(model_name: Optional[str]) -> Optional[str]:
    """The provider a model name points at: the "<provider>/" prefix when there
    is one, otherwise a guess from well-known model-name prefixes, otherwise
    `None`.

    Examples:
        infer_provider("anthropic/claude-opus-5") -> "anthropic"
        infer_provider("claude-opus-5") -> "anthropic"
        infer_provider("my-finetune") -> None
    """
    if not model_name:
        return None
    name = model_name.lower()
    if "/" in name:
        return name.split("/", 1)[0]
    for prefix, provider in _PROVIDER_NAME_PREFIXES:
        if name.startswith(prefix):
            return provider
    return None


def require_secret_api_key(
    secret: Optional[SecretStr],
    *,
    provider_label: str,
    env_var_name: str,
    param_hint: str,
) -> str:
    """
    Normalize and validate a provider API key stored as a SecretStr.

    Args:
        secret:
            The SecretStr coming from Settings or an explicit constructor arg.
        provider_label:
            Human readable provider name for error messages, such as Anthropic, or OpenAI etc
        env_var_name:
            The environment variable backing this key
        param_hint:
            A short hint telling users how to pass the key explicitly

    Returns:
        The underlying API key string.

    Raises:
        DeepEvalError: if the key is missing or empty.
    """
    if secret is None:
        raise DeepEvalError(
            f"{provider_label} API key is not configured. "
            f"Set {env_var_name} in your environment or pass "
            f"{param_hint}."
        )

    api_key = secret.get_secret_value()
    if not api_key:
        raise DeepEvalError(
            f"{provider_label} API key is empty. Please configure a valid key."
        )

    return api_key


def require_costs(
    model_data,
    model_name: str,
    input_token_envvar: str,
    output_token_envvar: str,
    cost_per_input_token: Optional[float] = None,
    cost_per_output_token: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Validates and returns the cost parameters (input and output tokens) for a model.

    Arguments:
    - model_data: The model's data object, which should contain `input_price` and `output_price`.
    - model_name: The model name used for error messaging.
    - cost_per_input_token: The input token cost provided during model initialization (optional).
    - cost_per_output_token: The output token cost provided during model initialization (optional).
    - input_token_envvar: The environment variable name for input cost.
    - output_token_envvar: The environment variable name for output cost.

    Returns:
    - A tuple of validated values (input_cost, output_cost). If the values are provided, they are returned.
      If not provided, they are fetched from settings or environment variables.
    """

    def validate_cost(
        value: Optional[float], envvar_name: str
    ) -> Optional[float]:
        """Helper function to validate the cost values."""
        if value is not None and value < 0:
            raise DeepEvalError(f"{envvar_name} must be >= 0.")
        return value

    # Validate provided token costs
    cost_per_input_token = validate_cost(
        cost_per_input_token, input_token_envvar
    )
    cost_per_output_token = validate_cost(
        cost_per_output_token, output_token_envvar
    )

    # If model data doesn't have pricing, use provided values or environment variables
    if model_data.input_price is None or model_data.output_price is None:
        if cost_per_input_token is None or cost_per_output_token is None:
            return None, None

        # Return the validated cost values as a tuple
        return cost_per_input_token, cost_per_output_token

    # If no custom cost values are provided, return model's default cost values
    return model_data.input_price, model_data.output_price


def normalize_kwargs_and_extract_aliases(
    provider_label: str,
    kwargs: Dict[str, Any],
    alias_map: Dict[str, list],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Normalize legacy keyword argument names according to alias_map.

    alias_map is of the form: {new_name: [old_name1, old_name2, ...]}

    - Returns (normalized_kwargs, extracted_values)
      where:
        - normalized_kwargs has all legacy keys removed (to prevent forwarding
          to downstream SDK clients).
        - extracted_values maps new_name -> value for any alias that was used.

    - Logs a warning for each legacy keyword used, so callers know they should
      migrate to the new name.
    """
    normalized = dict(kwargs)
    extracted: Dict[str, Any] = {}

    for new_name, old_names in alias_map.items():
        for old_name in old_names:
            if old_name in normalized:
                value = normalized.pop(old_name)

                logger.warning(
                    "%s keyword '%s' is deprecated; please use '%s' instead.",
                    provider_label,
                    old_name,
                    new_name,
                )

                # Only preserve the first alias value we see for a given new_name
                if new_name not in extracted:
                    extracted[new_name] = value

    return normalized, extracted
