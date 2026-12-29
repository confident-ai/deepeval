from typing import Dict, List, Optional

from pydantic import SecretStr

from deepeval.config.settings import get_settings
from deepeval.constants import ProviderSlug as PS
from deepeval.errors import DeepEvalError
from deepeval.models.llms.constants import BF16_MODELS_DATA, DEFAULT_BF16_MODEL
from deepeval.models.llms.gateway_model import DeepEvalOpenAICompatibleModel
from deepeval.models.llms.multimodal import reject_audio
from deepeval.models.utils import EvaluationCost, token_cost
from deepeval.test_case import Audio


class BF16Model(DeepEvalOpenAICompatibleModel):
    """BF16 (https://bf16.ai), reached through the OpenAI SDK.

    BF16 exposes an OpenAI-Chat-Completions compatible endpoint, so generation,
    structured outputs, retries and cost accounting come from
    ``DeepEvalOpenAICompatibleModel``. Known catalog models carry built-in
    pricing and capability metadata from ``BF16_MODELS_DATA``, while any model
    string is accepted for dynamic or newly released models.
    """

    PROVIDER_SLUG = PS.BF16
    PROVIDER_LABEL = "BF16"
    API_KEY_ENV_VAR = "BF16_API_KEY"
    API_KEY_PARAM_HINT = "`api_key` to BF16Model(...)"
    valid_multimodal_models: List[str] = [
        model_name
        for model_name, model_data in BF16_MODELS_DATA.items()
        if (
            model_data() if callable(model_data) else model_data
        ).supports_multimodal
    ]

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
        model = model or settings.BF16_MODEL_NAME or DEFAULT_BF16_MODEL

        if api_key is not None:
            # keep it secret, keep it safe from serializing, logging and alike
            self.api_key: Optional[SecretStr] = SecretStr(api_key)
        else:
            self.api_key = settings.BF16_API_KEY

        if base_url is not None:
            base_url = str(base_url).rstrip("/")
        elif settings.BF16_BASE_URL is not None:
            base_url = str(settings.BF16_BASE_URL).rstrip("/")
        else:
            base_url = "https://api.bf16.ai/v1"
        self.base_url = base_url

        self.cost_per_input_token = (
            cost_per_input_token
            if cost_per_input_token is not None
            else settings.BF16_COST_PER_INPUT_TOKEN
        )
        self.cost_per_output_token = (
            cost_per_output_token
            if cost_per_output_token is not None
            else settings.BF16_COST_PER_OUTPUT_TOKEN
        )
        if (
            self.cost_per_input_token is not None
            and self.cost_per_input_token < 0
        ):
            raise DeepEvalError("BF16_COST_PER_INPUT_TOKEN must be >= 0.")
        if (
            self.cost_per_output_token is not None
            and self.cost_per_output_token < 0
        ):
            raise DeepEvalError("BF16_COST_PER_OUTPUT_TOKEN must be >= 0.")

        if temperature is not None:
            temperature = float(temperature)
        elif settings.TEMPERATURE is not None:
            temperature = settings.TEMPERATURE
        else:
            temperature = 0.0
        if temperature < 0:
            raise DeepEvalError("Temperature must be >= 0.")
        self.temperature = temperature

        self.model_data = BF16_MODELS_DATA.get(model)

        self.kwargs = dict(kwargs)
        self.kwargs.pop("temperature", None)

        self.generation_kwargs = dict(generation_kwargs or {})
        self.generation_kwargs.pop("temperature", None)

        super().__init__(model)

    def _build_messages(
        self, prompt: str, audio: Optional[List[Audio]] = None
    ) -> List[Dict]:
        if self.supports_audio() is False:
            reject_audio(audio, "BF16Model")
        return super()._build_messages(prompt, audio)

    def calculate_cost(
        self,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        response=None,
    ) -> Optional[EvaluationCost]:
        cost = super().calculate_cost(
            input_tokens, output_tokens, response=response
        )
        if cost is not None:
            return cost
        if input_tokens is None and output_tokens is None:
            return None
        return token_cost(
            self.model_data, input_tokens or 0, output_tokens or 0
        )

    def supports_multimodal(self) -> bool:
        if self.model_data.supports_multimodal is not None:
            return self.model_data.supports_multimodal
        return super().supports_multimodal()

    def supports_audio(self) -> Optional[bool]:
        return self.model_data.supports_audio

    def supports_structured_outputs(self) -> Optional[bool]:
        return self.model_data.supports_structured_outputs

    def supports_json_mode(self) -> Optional[bool]:
        return self.model_data.supports_json

    def supports_temperature(self) -> Optional[bool]:
        return self.model_data.supports_temperature
