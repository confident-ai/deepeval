from typing import Dict, Optional

from pydantic import SecretStr

from deepeval.config.settings import get_settings
from deepeval.constants import ProviderSlug as PS
from deepeval.errors import DeepEvalError
from deepeval.models.llms.constants import DEFAULT_ATLASCLOUD_MODEL
from deepeval.models.llms.gateway_model import DeepEvalOpenAICompatibleModel


class AtlasCloudModel(DeepEvalOpenAICompatibleModel):
    """Atlas Cloud gateway (https://www.atlascloud.ai?utm_source=github&utm_medium=link&utm_campaign=deepeval), reached through the OpenAI SDK.

    Atlas Cloud is OpenAI-Chat-Completions compatible, so all of the generation,
    structured-output, retry and cost logic comes from
    ``DeepEvalOpenAICompatibleModel``; this class only resolves configuration.
    """

    PROVIDER_SLUG = PS.ATLASCLOUD
    PROVIDER_LABEL = "Atlas Cloud"
    API_KEY_ENV_VAR = "ATLASCLOUD_API_KEY"
    API_KEY_PARAM_HINT = "`api_key` to AtlasCloudModel(...)"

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
            model or settings.ATLASCLOUD_MODEL_NAME or DEFAULT_ATLASCLOUD_MODEL
        )

        if api_key is not None:
            # keep it secret, keep it safe from serializing, logging and alike
            self.api_key: Optional[SecretStr] = SecretStr(api_key)
        else:
            self.api_key = settings.ATLASCLOUD_API_KEY

        if base_url is not None:
            base_url = str(base_url).rstrip("/")
        elif settings.ATLASCLOUD_BASE_URL is not None:
            base_url = str(settings.ATLASCLOUD_BASE_URL).rstrip("/")
        else:
            base_url = "https://api.atlascloud.ai/v1"
        self.base_url = base_url

        self.cost_per_input_token = (
            cost_per_input_token
            if cost_per_input_token is not None
            else settings.ATLASCLOUD_COST_PER_INPUT_TOKEN
        )
        self.cost_per_output_token = (
            cost_per_output_token
            if cost_per_output_token is not None
            else settings.ATLASCLOUD_COST_PER_OUTPUT_TOKEN
        )

        if temperature is not None:
            temperature = float(temperature)
        elif settings.TEMPERATURE is not None:
            temperature = settings.TEMPERATURE
        else:
            temperature = 0.0
        if temperature < 0:
            raise DeepEvalError("Temperature must be >= 0.")
        self.temperature = temperature

        self.kwargs = dict(kwargs)
        self.kwargs.pop("temperature", None)

        self.generation_kwargs = dict(generation_kwargs or {})
        self.generation_kwargs.pop("temperature", None)

        super().__init__(model)
