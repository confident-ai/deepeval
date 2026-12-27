import os
from typing import Dict, Optional

from pydantic import SecretStr

from deepeval.config.settings import get_settings
from deepeval.constants import ProviderSlug as PS
from deepeval.errors import DeepEvalError
from deepeval.models.llms.gateway_model import DeepEvalOpenAICompatibleModel

DEFAULT_VERCEL_AI_GATEWAY_MODEL = "openai/gpt-4.1"
VERCEL_AI_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"


class VercelAIGatewayModel(DeepEvalOpenAICompatibleModel):
    """Vercel AI Gateway (https://vercel.com/docs/ai-gateway), reached through the OpenAI SDK.

    Vercel AI Gateway exposes an OpenAI-compatible Chat Completions API across 100+
    models with zero markup, automatic provider fallbacks, and spend tracking.
    """

    PROVIDER_SLUG = PS.VERCEL_AI_GATEWAY
    PROVIDER_LABEL = "Vercel AI Gateway"
    API_KEY_ENV_VAR = "AI_GATEWAY_API_KEY"
    API_KEY_PARAM_HINT = "`api_key` to VercelAIGatewayModel(...)"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        cost_per_input_token: Optional[float] = None,
        cost_per_output_token: Optional[float] = None,
        generation_kwargs: Optional[Dict] = None,
        **kwargs,
    ):
        settings = get_settings()
        model = (
            model
            or os.getenv("VERCEL_AI_GATEWAY_MODEL_NAME")
            or DEFAULT_VERCEL_AI_GATEWAY_MODEL
        )

        resolved_key = (
            api_key
            or os.getenv("AI_GATEWAY_API_KEY")
            or os.getenv("VERCEL_AI_GATEWAY_API_KEY")
        )
        self.api_key: Optional[SecretStr] = (
            SecretStr(resolved_key) if resolved_key is not None else None
        )

        if base_url is not None:
            self.base_url = str(base_url).rstrip("/")
        else:
            self.base_url = (
                os.getenv("VERCEL_AI_GATEWAY_BASE_URL") or VERCEL_AI_GATEWAY_BASE_URL
            ).rstrip("/")

        self.cost_per_input_token = cost_per_input_token
        self.cost_per_output_token = cost_per_output_token

        if temperature is not None:
            temperature = float(temperature)
        elif settings.TEMPERATURE is not None:
            temperature = settings.TEMPERATURE
        else:
            temperature = 0.0
        if temperature < 0:
            raise DeepEvalError("Temperature must be >= 0.")
        self.temperature = temperature

        super().__init__(
            model=model,
            generation_kwargs=generation_kwargs,
            **kwargs,
        )
