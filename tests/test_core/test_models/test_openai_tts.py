"""Synthesis on `OpenAITTSModel`, over `/v1/audio/speech` and Realtime."""

import base64
import io
import wave
from types import SimpleNamespace
from typing import List

import pytest
from openai import OpenAIError

from deepeval.models.tts.openai.openai import (
    _STREAM_FRAME_BYTES,
    DEFAULT_TTS_MODEL,
    OpenAITTSModel,
)

_SAMPLE_RATE = 24000


class _FakeStreamedResponse:
    def __init__(self, reads: List[bytes]):
        self._reads = reads

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def iter_bytes(self, *args, **kwargs):
        for read in self._reads:
            yield read


class _FakeSpeech:
    def __init__(self, reads: List[bytes]):
        self._reads = reads
        self.calls: List[dict] = []

    @property
    def with_streaming_response(self):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeStreamedResponse(self._reads)


class _FakeClient:
    def __init__(self, speech: _FakeSpeech):
        self.audio = type("_Audio", (), {"speech": speech})()


def _model(reads: List[bytes], **kwargs) -> tuple:
    kwargs.setdefault("model", "gpt-4o-mini-tts")
    model = OpenAITTSModel(api_key="test-key", **kwargs)
    speech = _FakeSpeech(reads)
    model._async_client = _FakeClient(speech)
    return model, speech


async def _collect(model, text: str = "Hello there.", **kwargs) -> List:
    return [chunk async for chunk in model.a_synthesize_stream(text, **kwargs)]


@pytest.mark.asyncio
async def test_stream_yields_fixed_frames_with_a_final_flag():
    # Three and a half frames, arriving in reads that straddle frame edges.
    audio = bytes(range(256)) * 66  # 16,896 bytes
    reads = [audio[i : i + 1000] for i in range(0, len(audio), 1000)]
    model, _ = _model(reads)

    chunks = await _collect(model)

    sizes = [len(chunk.get_bytes()) for chunk in chunks]
    remainder = len(audio) % _STREAM_FRAME_BYTES
    assert sizes == [_STREAM_FRAME_BYTES] * 3 + [remainder]
    assert [chunk.final for chunk in chunks] == [False, False, False, True]
    assert b"".join(chunk.get_bytes() for chunk in chunks) == audio


@pytest.mark.asyncio
async def test_stream_describes_its_frames_as_pcm():
    model, _ = _model([b"\x01\x02" * 100])

    (chunk,) = await _collect(model)

    assert chunk.mimeType == "audio/pcm"
    assert chunk.encoding == "pcm"
    assert chunk.sampleRate == _SAMPLE_RATE
    assert chunk.duration == pytest.approx(200 / 2 / _SAMPLE_RATE)
    assert chunk.final is True


@pytest.mark.asyncio
async def test_stream_requests_pcm_even_when_configured_for_a_container():
    model, speech = _model([b"\x00\x00" * 10], response_format="mp3")

    await _collect(model, voice="coral")

    assert speech.calls[0]["response_format"] == "pcm"
    assert speech.calls[0]["voice"] == "coral"


@pytest.mark.asyncio
async def test_an_exact_multiple_of_a_frame_still_ends_with_a_final_chunk():
    model, _ = _model([b"\x07\x00" * _STREAM_FRAME_BYTES])

    chunks = await _collect(model)

    assert [len(c.get_bytes()) for c in chunks] == [_STREAM_FRAME_BYTES] * 2
    assert [c.final for c in chunks] == [False, True]


@pytest.mark.asyncio
async def test_streaming_is_advertised():
    model, _ = _model([])

    assert model.supports_streaming() is True


# --- Realtime models (the default) -----------------------------------------


def _event(type_: str, **fields):
    return SimpleNamespace(type=type_, **fields)


def _delta(pcm: bytes):
    return _event(
        "response.output_audio.delta", delta=base64.b64encode(pcm).decode()
    )


def _done(status: str = "completed"):
    return _event("response.done", response=SimpleNamespace(status=status))


class _FakeRealtimeConnection:
    """Records what is sent and replays server events, sync or async."""

    def __init__(self, events: List):
        self._events = events
        self.sent: List[tuple] = []
        self.session = SimpleNamespace(update=self._record("session.update"))
        self.conversation = SimpleNamespace(
            item=SimpleNamespace(create=self._record("item.create"))
        )
        self.response = SimpleNamespace(create=self._record("response.create"))

    def _record(self, name):
        def send(**kwargs):
            self.sent.append((name, kwargs))
            return _Awaitable()

        return send

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def __iter__(self):
        return iter(self._events)

    async def __aiter__(self):
        for event in self._events:
            yield event


class _Awaitable:
    """Lets one fake method serve both the sync and the async connection."""

    def __await__(self):
        return iter(())


class _FakeRealtimeClient:
    def __init__(self, connection: _FakeRealtimeConnection):
        self.connection = connection
        self.models: List[str] = []
        self.realtime = SimpleNamespace(connect=self._connect)

    def _connect(self, *, model):
        self.models.append(model)
        return self.connection


def _realtime_model(events: List, **kwargs):
    model = OpenAITTSModel(api_key="test-key", **kwargs)
    client = _FakeRealtimeClient(_FakeRealtimeConnection(events))
    model.model = client
    model._async_client = client
    return model, client


def _session(client) -> dict:
    (session,) = [
        kwargs["session"]
        for name, kwargs in client.connection.sent
        if name == "session.update"
    ]
    return session


def test_default_is_a_model_openai_still_serves():
    # Every /v1/audio/speech model shuts down on 2027-01-06.
    assert DEFAULT_TTS_MODEL == "gpt-realtime-2.1-mini"
    assert OpenAITTSModel(api_key="k").get_model_name() == DEFAULT_TTS_MODEL


def test_realtime_synthesis_returns_wav_of_the_spoken_pcm():
    pcm = b"\x01\x00\x02\x00" * 50
    model, client = _realtime_model(
        [
            _event("session.updated"),
            _delta(pcm[:100]),
            _delta(pcm[100:]),
            _done(),
        ]
    )

    audio, cost = model.synthesize("Hello there.", voice="coral")

    assert client.models == ["gpt-realtime-2.1-mini"]
    assert audio.mimeType == "audio/wav"
    assert audio.sampleRate == _SAMPLE_RATE
    with wave.open(io.BytesIO(audio.get_bytes())) as wav:
        assert wav.getframerate() == _SAMPLE_RATE
        assert wav.getnchannels() == 1
        assert wav.readframes(wav.getnframes()) == pcm
    assert cost is None  # unpriced unless cost_per_1m_chars is passed
    session = _session(client)
    assert session["output_modalities"] == ["audio"]
    assert session["audio"]["output"]["voice"] == "coral"
    assert session["audio"]["output"]["format"] == {
        "type": "audio/pcm",
        "rate": _SAMPLE_RATE,
    }
    (item,) = [
        k["item"] for n, k in client.connection.sent if n == "item.create"
    ]
    assert item["content"] == [{"type": "input_text", "text": "Hello there."}]


def test_realtime_keeps_speech_instructions_as_delivery_direction():
    model, client = _realtime_model(
        [_done()],
        generation_kwargs={"instructions": "Sound tired.", "speed": 1.2},
    )

    model.synthesize("Hi.")

    session = _session(client)
    assert session["instructions"].startswith("You are a text-to-speech engine")
    assert session["instructions"].endswith("Delivery: Sound tired.")
    assert session["audio"]["output"]["speed"] == 1.2
    assert "speed" not in session


@pytest.mark.asyncio
async def test_realtime_async_synthesis_and_streaming():
    pcm = b"\x07\x00" * _STREAM_FRAME_BYTES
    model, _ = _realtime_model([_delta(pcm), _done()], response_format="pcm")

    audio, _ = await model.a_synthesize("Hi.")
    chunks = await _collect(model)

    assert audio.get_bytes() == pcm
    assert b"".join(c.get_bytes() for c in chunks) == pcm
    assert [c.final for c in chunks] == [False, True]


@pytest.mark.parametrize(
    "events, message",
    [
        (
            [_event("error", error=SimpleNamespace(message="bad voice"))],
            "bad voice",
        ),
        ([_delta(b"\x00\x00"), _done("failed")], "did not complete"),
        ([_delta(b"\x00\x00")], "closed before"),
    ],
)
def test_realtime_failures_raise(events, message):
    model, _ = _realtime_model(events)

    with pytest.raises(OpenAIError, match=message):
        model.synthesize.__wrapped__(model, "Hi.")


def test_realtime_rejects_container_formats_it_cannot_return():
    model, _ = _realtime_model([_done()], response_format="mp3")

    with pytest.raises(ValueError, match="PCM audio only"):
        model.synthesize("Hi.")
