from typing import TYPE_CHECKING, Optional, Tuple, Union, Dict, List
from pydantic import BaseModel
import base64
import inspect

from deepeval.errors import DeepEvalError
from deepeval.config.settings import get_settings
from deepeval.utils import require_dependency, require_param
from deepeval.models.retry_policy import (
    create_retry_decorator,
)
from deepeval.test_case import Audio, MLLMImage
from deepeval.models import DeepEvalBaseLLM
from deepeval.models.llms.multimodal import (
    fetch_remote_image,
    multimodal_parts,
    reject_audio,
)
from deepeval.constants import ProviderSlug as PS
from deepeval.models.llms.constants import OLLAMA_MODELS_DATA

if TYPE_CHECKING:
    from ollama import ChatResponse

retry_ollama = create_retry_decorator(PS.OLLAMA)


class OllamaModel(DeepEvalBaseLLM):
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        generation_kwargs: Optional[Dict] = None,
        **kwargs,
    ):
        settings = get_settings()
        model = model or settings.OLLAMA_MODEL_NAME
        self.model_data = OLLAMA_MODELS_DATA.get(model)

        if base_url is not None:
            self.base_url = str(base_url).rstrip("/")
        elif settings.LOCAL_MODEL_BASE_URL is not None:
            self.base_url = str(settings.LOCAL_MODEL_BASE_URL).rstrip("/")
        else:
            self.base_url = "http://localhost:11434"

        if temperature is not None:
            temperature = float(temperature)
        elif settings.TEMPERATURE is not None:
            temperature = settings.TEMPERATURE
        else:
            temperature = 0.0

        # validation
        model = require_param(
            model,
            provider_label="OllamaModel",
            env_var_name="LOCAL_MODEL_NAME",
            param_hint="model",
        )

        if temperature < 0:
            raise DeepEvalError("Temperature must be >= 0.")
        self.temperature = temperature
        # Keep sanitized kwargs for client call to strip legacy keys
        self.kwargs = kwargs
        self.kwargs.pop("temperature", None)

        self.generation_kwargs = dict(generation_kwargs or {})
        self.generation_kwargs.pop("temperature", None)

        super().__init__(model)

    ###############################################
    # Other generate functions
    ###############################################

    @retry_ollama
    def generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], float]:
        messages = self._prompt_messages(prompt, audio)

        chat_model = self.load_model()
        try:
            response: ChatResponse = chat_model.chat(
                model=self.name,
                messages=messages,
                format=schema.model_json_schema() if schema else None,
                options={
                    **{"temperature": self.temperature},
                    **self.generation_kwargs,
                },
            )
        finally:
            self._close_client(chat_model)
        return (
            (
                schema.model_validate_json(response.message.content)
                if schema
                else response.message.content
            ),
            0,
        )

    @retry_ollama
    async def a_generate(
        self,
        prompt: str,
        schema: Optional[BaseModel] = None,
        audio: Optional[List[Audio]] = None,
    ) -> Tuple[Union[str, BaseModel], float]:
        messages = self._prompt_messages(prompt, audio)

        chat_model = self.load_model(async_mode=True)
        try:
            response: ChatResponse = await chat_model.chat(
                model=self.name,
                messages=messages,
                format=schema.model_json_schema() if schema else None,
                options={
                    **{"temperature": self.temperature},
                    **self.generation_kwargs,
                },
            )
        finally:
            await self._a_close_client(chat_model)
        return (
            (
                schema.model_validate_json(response.message.content)
                if schema
                else response.message.content
            ),
            0,
        )

    def _prompt_messages(
        self, prompt: str, audio: Optional[List[Audio]] = None
    ) -> List[Dict]:
        # Ollama chat messages carry text and images only, no audio.
        reject_audio(audio, "OllamaModel")
        parts = multimodal_parts(prompt)
        if parts is None:
            return [{"role": "user", "content": prompt}]

        messages = []
        for element in parts:
            if isinstance(element, str):
                messages.append(
                    {
                        "role": "user",
                        "content": element,
                    }
                )
            elif isinstance(element, MLLMImage):
                if element.url and not element.local:
                    import requests
                    from PIL import Image
                    import io

                    try:
                        image_data, _ = fetch_remote_image(element)

                        # Convert to JPEG and encode
                        image = Image.open(io.BytesIO(image_data))
                        buffered = io.BytesIO()

                        # Convert RGBA/LA/P to RGB for JPEG
                        if image.mode in ("RGBA", "LA", "P"):
                            image = image.convert("RGB")

                        image.save(buffered, format="JPEG")
                        img_b64 = base64.b64encode(buffered.getvalue()).decode()

                    except (requests.exceptions.RequestException, OSError) as e:
                        print(f"Image fetch/encode failed: {e}")
                        raise
                else:
                    element.ensure_images_loaded()
                    img_b64 = element.dataBase64

                messages.append(
                    {
                        "role": "user",
                        "images": [img_b64],
                    }
                )

        return messages

    ###############################################
    # Capabilities
    ###############################################

    def supports_log_probs(self) -> Union[bool, None]:
        return self.model_data.supports_log_probs

    def supports_temperature(self) -> Union[bool, None]:
        return self.model_data.supports_temperature

    def supports_multimodal(self) -> Union[bool, None]:
        return self.model_data.supports_multimodal

    def supports_audio(self) -> bool:
        return False

    def supports_structured_outputs(self) -> Union[bool, None]:
        return self.model_data.supports_structured_outputs

    def supports_json_mode(self) -> Union[bool, None]:
        return self.model_data.supports_json

    ###############################################
    # Model
    ###############################################

    def load_model(self, async_mode: bool = False):
        ollama = require_dependency(
            "ollama",
            provider_label="OllamaModel",
            install_hint="Install it with `pip install ollama`.",
        )
        if not async_mode:
            return self._build_client(ollama.Client)
        return self._build_client(ollama.AsyncClient)

    def _client_kwargs(self) -> Dict:
        """Return kwargs forwarded to the underlying Ollama Client/AsyncClient."""
        return dict(self.kwargs or {})

    def _build_client(self, cls):
        kw = dict(
            host=self.base_url,
            **self._client_kwargs(),
        )
        return cls(**kw)

    def _owns_transport(self) -> bool:
        # A user-supplied httpx transport, passed as transport= or through
        # mounts=, may be shared across calls; closing the client would close
        # it too, so leave those clients open. transport=None and mounts that
        # map only to None leave httpx to build (and own) its transports.
        kwargs = self._client_kwargs()
        mounts = kwargs.get("mounts") or {}
        return kwargs.get("transport") is None and not any(mounts.values())

    @staticmethod
    def _closer(client):
        # Newer ollama clients have close(); older ones (e.g. 0.6.1) don't, so
        # fall back to the httpx client they wrap.
        close = getattr(client, "close", None)
        if close is not None:
            return close
        http_client = getattr(client, "_client", None)
        if http_client is None:
            return None
        return getattr(http_client, "aclose", None) or http_client.close

    def _close_client(self, client) -> None:
        """Close a client built for a single generate() call."""
        close = self._closer(client)
        if close is not None and self._owns_transport():
            close()

    async def _a_close_client(self, client) -> None:
        """Close a client built for a single a_generate() call, in its own loop."""
        close = self._closer(client)
        if close is not None and self._owns_transport():
            result = close()
            if inspect.isawaitable(result):
                await result

    def get_model_name(self):
        return f"{self.name} (Ollama)"
