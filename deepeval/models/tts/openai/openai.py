import base64
from typing import AsyncGenerator, Optional, Dict, Tuple
from pydantic import SecretStr
from openai import OpenAI, AsyncOpenAI, OpenAIError

from deepeval.test_case import Audio, AudioChunk
from deepeval.voice.connectors import audio_utils
from deepeval.models.base_model import DeepEvalBaseTTS
from deepeval.models.tts._frames import frame_pcm_stream, frame_size_bytes
from deepeval.models.utils import parse_model_name, require_secret_api_key
from deepeval.models.retry_policy import create_retry_decorator
from deepeval.constants import ProviderSlug as PS
from deepeval.config.settings import get_settings

retry_openai = create_retry_decorator(PS.OPENAI)

# OpenAI shuts down every `/v1/audio/speech` model (`tts-1`, `tts-1-hd`,
# `gpt-4o-mini-tts`) on 2027-01-06 and names `gpt-realtime-2.1-mini` as the
# replacement, which is served only by the Realtime API. Realtime models are
# therefore spoken over a Realtime session; any other name still goes to
# `/v1/audio/speech`, for the retiring models until then and for
# OpenAI-compatible servers behind `base_url`.
DEFAULT_TTS_MODEL = "gpt-realtime-2.1-mini"
DEFAULT_VOICE = "alloy"
_REALTIME_MODEL_PREFIX = "gpt-realtime"
# A Realtime model answers whatever it is sent, so it has to be told to read
# the text out rather than reply to it.
_REALTIME_INSTRUCTIONS = (
    "You are a text-to-speech engine. Speak the user's message aloud exactly "
    "as written, word for word. Do not answer it, comment on it, translate "
    "it, or add anything before or after it."
)
# Realtime returns raw 16-bit mono PCM only.
_REALTIME_FORMATS = ("wav", "pcm")

_OPENAI_TTS_SAMPLE_RATE = 24000
_FORMAT_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}
# A chunk has to be playable on its own, which rules out every container
# format above: their headers declare a length the first chunk does not have
# yet. Streaming is therefore always raw 16-bit mono PCM at 24 kHz.
_STREAM_FORMAT = "pcm"
_STREAM_FRAME_BYTES = frame_size_bytes(_OPENAI_TTS_SAMPLE_RATE)
_TTS_PRICE_PER_1M_CHARS = {
    "tts-1": 15.0,
    "tts-1-hd": 30.0,
    "gpt-4o-mini-tts": 12.0,
}


def _speech_request(text: str) -> dict:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }


def _realtime_audio(event) -> Optional[bytes]:
    """The audio one Realtime event carries: `b""` for none, `None` once done."""
    if event.type == "error":
        raise OpenAIError(f"Realtime speech failed: {event.error.message}")
    if event.type == "response.output_audio.delta":
        return base64.b64decode(event.delta)
    if event.type == "response.done":
        if event.response.status != "completed":
            raise OpenAIError(
                f"Realtime speech did not complete: {event.response.status}"
            )
        return None
    return b""


class OpenAITTSModel(DeepEvalBaseTTS):
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        voice: Optional[str] = None,
        response_format: str = "wav",
        cost_per_1m_chars: Optional[float] = None,
        generation_kwargs: Optional[Dict] = None,
        **kwargs,
    ):
        settings = get_settings()
        self.name = parse_model_name(model or DEFAULT_TTS_MODEL)
        self.cost_per_1m_chars = (
            cost_per_1m_chars
            if cost_per_1m_chars is not None
            else _TTS_PRICE_PER_1M_CHARS.get(self.name)
        )
        self.api_key = (
            SecretStr(api_key)
            if api_key is not None
            else settings.OPENAI_API_KEY
        )
        self.base_url = (
            str(base_url).rstrip("/") if base_url is not None else None
        )
        self.voice = voice or DEFAULT_VOICE
        self.response_format = response_format
        self.generation_kwargs = generation_kwargs or {}
        self.kwargs = kwargs
        self._async_client: Optional[AsyncOpenAI] = None
        self.model = self.load_model()

    def load_model(self) -> OpenAI:
        return self._build_client(OpenAI)

    def _build_client(self, cls):
        api_key = require_secret_api_key(
            self.api_key,
            provider_label="OpenAI",
            env_var_name="OPENAI_API_KEY",
            param_hint="`api_key` to OpenAITTSModel(...)",
        )
        return cls(api_key=api_key, base_url=self.base_url, **self.kwargs)

    def _async(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = self._build_client(AsyncOpenAI)
        return self._async_client

    def _to_audio(self, data: bytes, fmt: str) -> Audio:
        return Audio.from_bytes(
            audio_utils.normalize_wav_bytes(data),
            _FORMAT_MIME.get(fmt, "audio/wav"),
            sampleRate=_OPENAI_TTS_SAMPLE_RATE,
            encoding=fmt,
        )

    def synthesis_cost(self, text: str) -> Optional[float]:
        if self.cost_per_1m_chars is None:
            return None
        return len(text) / 1e6 * self.cost_per_1m_chars

    def _uses_realtime(self) -> bool:
        return self.name.startswith(_REALTIME_MODEL_PREFIX)

    def _realtime_session(self, voice: Optional[str], kwargs: Dict) -> dict:
        options = {**self.generation_kwargs, **kwargs}
        instructions = _REALTIME_INSTRUCTIONS
        # On `/v1/audio/speech`, `instructions` directs the delivery (tone,
        # pace), so it is kept as that rather than replacing the read-aloud
        # instruction.
        direction = options.pop("instructions", None)
        if direction:
            instructions += f"\n\nDelivery: {direction}"
        output = {
            "format": {"type": "audio/pcm", "rate": _OPENAI_TTS_SAMPLE_RATE},
            "voice": voice or self.voice,
        }
        speed = options.pop("speed", None)
        if speed is not None:
            output["speed"] = speed
        return {
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": instructions,
            "audio": {"output": output},
            **options,
        }

    def _realtime_pcm(self, text: str, voice: Optional[str], kwargs) -> bytes:
        with self.model.realtime.connect(model=self.name) as connection:
            connection.session.update(
                session=self._realtime_session(voice, kwargs)
            )
            connection.conversation.item.create(item=_speech_request(text))
            connection.response.create()
            pcm = bytearray()
            for event in connection:
                audio = _realtime_audio(event)
                if audio is None:
                    return bytes(pcm)
                pcm.extend(audio)
        raise OpenAIError("Realtime closed before the speech was complete")

    async def _a_realtime_pcm(
        self, text: str, voice: Optional[str], kwargs
    ) -> AsyncGenerator[bytes, None]:
        async with self._async().realtime.connect(
            model=self.name
        ) as connection:
            await connection.session.update(
                session=self._realtime_session(voice, kwargs)
            )
            await connection.conversation.item.create(
                item=_speech_request(text)
            )
            await connection.response.create()
            async for event in connection:
                audio = _realtime_audio(event)
                if audio is None:
                    return
                if audio:
                    yield audio
        raise OpenAIError("Realtime closed before the speech was complete")

    def _realtime_format(self, response_format: Optional[str]) -> str:
        fmt = response_format or self.response_format
        if fmt not in _REALTIME_FORMATS:
            raise ValueError(
                f"`{self.name}` speaks over the Realtime API, which returns "
                f"PCM audio only: use response_format 'wav' or 'pcm', not "
                f"'{fmt}'."
            )
        return fmt

    def _pcm_to_audio(self, pcm: bytes, fmt: str) -> Audio:
        if fmt == "wav":
            pcm = audio_utils.pcm16_to_wav_bytes(pcm, _OPENAI_TTS_SAMPLE_RATE)
        return Audio.from_bytes(
            pcm,
            _FORMAT_MIME[fmt],
            sampleRate=_OPENAI_TTS_SAMPLE_RATE,
            encoding=fmt,
        )

    @retry_openai
    def synthesize(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        response_format: Optional[str] = None,
        **kwargs,
    ) -> Tuple[Audio, Optional[float]]:
        if self._uses_realtime():
            fmt = self._realtime_format(response_format)
            pcm = self._realtime_pcm(text, voice, kwargs)
            return self._pcm_to_audio(pcm, fmt), self.synthesis_cost(text)
        fmt = response_format or self.response_format
        response = self.model.audio.speech.create(
            model=self.name,
            voice=voice or self.voice,
            input=text,
            response_format=fmt,
            **{**self.generation_kwargs, **kwargs},
        )
        return self._to_audio(response.content, fmt), self.synthesis_cost(text)

    @retry_openai
    async def a_synthesize(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        response_format: Optional[str] = None,
        **kwargs,
    ) -> Tuple[Audio, Optional[float]]:
        if self._uses_realtime():
            fmt = self._realtime_format(response_format)
            pcm = b"".join(
                [
                    audio
                    async for audio in self._a_realtime_pcm(text, voice, kwargs)
                ]
            )
            return self._pcm_to_audio(pcm, fmt), self.synthesis_cost(text)
        fmt = response_format or self.response_format
        response = await self._async().audio.speech.create(
            model=self.name,
            voice=voice or self.voice,
            input=text,
            response_format=fmt,
            **{**self.generation_kwargs, **kwargs},
        )
        return self._to_audio(response.content, fmt), self.synthesis_cost(text)

    async def a_synthesize_stream(
        self,
        text: str,
        *args,
        voice: Optional[str] = None,
        **kwargs,
    ) -> AsyncGenerator[AudioChunk, None]:
        """Yield speech in frames as it is synthesized, rather than all at once.

        Waiting for a whole utterance before any of it can be played puts the
        entire synthesis time in front of the first word. Streaming lets a
        caller start speaking after the first frame, so what is left to
        synthesize is spoken over.
        """

        async def _reads():
            if self._uses_realtime():
                async for audio in self._a_realtime_pcm(text, voice, kwargs):
                    yield audio
                return
            async with (
                self._async().audio.speech.with_streaming_response.create(
                    model=self.name,
                    voice=voice or self.voice,
                    input=text,
                    response_format=_STREAM_FORMAT,
                    **{**self.generation_kwargs, **kwargs},
                )
            ) as response:
                async for data in response.iter_bytes():
                    yield data

        async for chunk in frame_pcm_stream(
            _reads(), sample_rate=_OPENAI_TTS_SAMPLE_RATE
        ):
            yield chunk

    def supports_streaming(self) -> bool:
        return True

    def get_model_name(self) -> str:
        return self.name
