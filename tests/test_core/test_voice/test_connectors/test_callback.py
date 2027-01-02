import asyncio
import contextlib
import os
import time
import wave
from array import array

import pytest

from deepeval.dataset import ConversationalGolden
from deepeval.simulator import ConversationSimulator
from deepeval.simulator.conversation_simulator import _VoiceSession
from deepeval.test_case import Audio, Turn
from deepeval.voice import CallbackVoiceConnector, VoiceConfig
from deepeval.voice.connectors import audio_utils
from deepeval.voice.connectors.types import ConnectorTurn
from deepeval.voice.recording import CallRecorder, RecordingConnector
from deepeval.voice.timeline import build_audio_timeline
from tests.test_core.test_simulator.helpers import StaticSimulatorModel
from tests.test_core.test_voice.helpers import RATE, StubSTT, StubTTS, wav_audio


class _VirtualClock:
    """Deterministic monotonic clock + asyncio.sleep pair for pacing tests."""

    def __init__(self, start: float = 100.0, early_wakeup: float = 0.0):
        self.now = start
        self.early_wakeup = early_wakeup
        self.sleeps: list[float] = []

    def perf_counter(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds - self.early_wakeup)

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _patch_clock(
    monkeypatch, *, start: float = 100.0, early_wakeup: float = 0.0
) -> _VirtualClock:
    clock = _VirtualClock(start=start, early_wakeup=early_wakeup)
    monkeypatch.setattr(time, "perf_counter", clock.perf_counter)
    monkeypatch.setattr(asyncio, "sleep", clock.sleep)
    return clock


@pytest.mark.asyncio
@pytest.mark.parametrize("return_kind", ["sync_audio", "async_audio", "turn"])
async def test_exchange_turn_records_audio_started_at_before_playback_sleep(
    monkeypatch, return_kind
):
    clock = _patch_clock(monkeypatch, start=100.0)

    user_audio = wav_audio(0.05)
    reply_audio = wav_audio(0.30)

    def _sync_audio(_: Audio) -> Audio:
        clock.advance(0.02)
        return reply_audio

    async def _async_audio(_: Audio) -> Audio:
        clock.advance(0.02)
        return reply_audio

    async def _turn_agent(_: Audio) -> ConnectorTurn:
        clock.advance(0.02)
        return ConnectorTurn(audio=reply_audio, transcript="Agent reply")

    agents = {
        "sync_audio": _sync_audio,
        "async_audio": _async_audio,
        "turn": _turn_agent,
    }
    connector = CallbackVoiceConnector(agents[return_kind], sample_rate=RATE)
    turn = await connector.exchange_turn(user_audio)

    assert clock.sleeps == [pytest.approx(0.05), pytest.approx(0.30)]
    assert turn.input_audio_started_at == pytest.approx(100.0)
    assert turn.input_audio_ended_at == pytest.approx(100.05)
    assert turn.latency_ms == pytest.approx(20.0)
    assert turn.audio_started_at == pytest.approx(100.07)
    assert (
        turn.audio_started_at - turn.input_audio_ended_at
    ) * 1000.0 == pytest.approx(turn.latency_ms)


@pytest.mark.asyncio
@pytest.mark.parametrize("return_kind", ["audio", "turn"])
async def test_exchange_turn_clamps_early_sleep_wakeup_to_input_end(
    monkeypatch, return_kind
):
    # Simulate OS sleep returning 2ms early so perf_counter() < input_ended_at.
    clock = _patch_clock(monkeypatch, start=100.0, early_wakeup=0.002)

    user_audio = wav_audio(0.05)
    reply_audio = wav_audio(0.20)
    agent = (
        (lambda _: reply_audio)
        if return_kind == "audio"
        else (lambda _: ConnectorTurn(audio=reply_audio, transcript="Reply"))
    )

    connector = CallbackVoiceConnector(agent, sample_rate=RATE)
    turn = await connector.exchange_turn(user_audio)

    assert clock.sleeps == [pytest.approx(0.05), pytest.approx(0.20)]
    assert turn.input_audio_ended_at == pytest.approx(100.05)
    assert turn.latency_ms == 0.0
    assert turn.audio_started_at == pytest.approx(100.05)


@pytest.mark.asyncio
async def test_exchange_turn_handles_inferred_zero_and_negative_durations(
    monkeypatch,
):
    clock = _patch_clock(monkeypatch, start=50.0)

    # WAV without explicit duration metadata: _audio_seconds decodes PCM.
    raw_user = Audio.from_bytes(
        audio_utils.pcm16_to_wav_bytes(
            b"\xe8\x03" * int(RATE * 0.10), sample_rate=RATE
        ),
        "audio/wav",
    )
    raw_reply = Audio.from_bytes(
        audio_utils.pcm16_to_wav_bytes(
            b"\xe8\x03" * int(RATE * 0.25), sample_rate=RATE
        ),
        "audio/wav",
    )
    assert raw_user.duration is None and raw_reply.duration is None

    connector = CallbackVoiceConnector(lambda _: raw_reply, sample_rate=RATE)
    turn = await connector.exchange_turn(raw_user)
    assert clock.sleeps == [pytest.approx(0.10), pytest.approx(0.25)]
    assert turn.input_audio_ended_at == pytest.approx(50.10)
    assert turn.audio_started_at == pytest.approx(50.10)

    # Explicit 0.0 and negative durations must not decode WAV or sleep < 0.
    for explicit in (0.0, -0.5):
        clock.sleeps.clear()
        user_override = wav_audio(0.05)
        user_override.duration = explicit
        turn = await connector.exchange_turn(user_override)
        assert clock.sleeps == [0.0, pytest.approx(0.25)]
        assert turn.input_audio_ended_at == turn.input_audio_started_at
        assert turn.audio_started_at == turn.input_audio_ended_at


@pytest.mark.asyncio
async def test_exchange_turn_preserves_caller_supplied_connector_turn_timing(
    monkeypatch,
):
    clock = _patch_clock(monkeypatch, start=200.0)

    custom_turn = ConnectorTurn(
        audio=wav_audio(0.20),
        transcript="Custom",
        latency_ms=42.0,
        input_audio_started_at=199.0,
        input_audio_ended_at=199.5,
        audio_started_at=199.542,
    )
    connector = CallbackVoiceConnector(lambda _: custom_turn, sample_rate=RATE)
    result = await connector.exchange_turn(wav_audio(0.05))

    assert result is custom_turn
    assert result.latency_ms == 42.0
    assert result.input_audio_started_at == 199.0
    assert result.input_audio_ended_at == 199.5
    assert result.audio_started_at == 199.542
    assert clock.sleeps == [pytest.approx(0.05), pytest.approx(0.20)]

    # Partial override with falsy 0.0 latency_ms must stay 0.0 while missing
    # timestamps are filled from the exchange clock.
    def _partial_agent(_: Audio) -> ConnectorTurn:
        clock.advance(0.03)
        return ConnectorTurn(
            audio=wav_audio(0.15), transcript="Partial", latency_ms=0.0
        )

    partial = await CallbackVoiceConnector(
        _partial_agent, sample_rate=RATE
    ).exchange_turn(wav_audio(0.05))
    assert partial.latency_ms == 0.0
    assert partial.audio_started_at == pytest.approx(
        partial.input_audio_ended_at + 0.03
    )


@pytest.mark.asyncio
async def test_recording_connector_aligns_audio_callback_without_phantom_gap(
    monkeypatch,
):
    clock = _patch_clock(monkeypatch, start=100.0)

    # Use user + think > CallRecorder's 0.25s jitter threshold so the tape
    # records an explicit agent start offset rather than collapsing jitter.
    user_audio = wav_audio(0.30)
    reply_audio = wav_audio(0.40)

    def _agent(_: Audio) -> Audio:
        clock.advance(0.05)
        return reply_audio

    recorder = CallRecorder(sample_rate=RATE)
    recorder.start(clock.perf_counter())
    connector = RecordingConnector(
        CallbackVoiceConnector(_agent, sample_rate=RATE), recorder
    )

    await connector.exchange_turn(user_audio)
    path = recorder.finish()
    assert path is not None
    try:
        with contextlib.closing(wave.open(path, "rb")) as reader:
            frames = reader.readframes(reader.getnframes())
            nframes = reader.getnframes()
            channels = reader.getnchannels()

        assert channels == 2
        # Total stereo span: 0.30s user + 0.05s think + 0.40s agent = 0.75s
        # (pre-fix bug placed agent at 0.75s, inflating tape to 1.15s).
        assert nframes == pytest.approx(int(0.75 * RATE), abs=2)
        # Decode full 16-bit right-channel PCM samples (agent track).
        right_samples = array("h", frames)[1::2]
        agent_start = int(0.35 * RATE)
        assert all(s == 0 for s in right_samples[: agent_start - 2])
        assert any(
            s != 0 for s in right_samples[agent_start + 2 : agent_start + 20]
        )
    finally:
        os.unlink(path)


@pytest.mark.asyncio
async def test_voice_exchange_start_time_matches_latency_for_audio_callback(
    monkeypatch,
):
    clock = _patch_clock(monkeypatch, start=100.0)

    user_audio = wav_audio(0.05)
    reply_audio = wav_audio(0.30)

    def _agent(_: Audio) -> Audio:
        clock.advance(0.02)
        return reply_audio

    connector = CallbackVoiceConnector(_agent, sample_rate=RATE)
    simulator = ConversationSimulator(
        simulator_model=StaticSimulatorModel(),
        voice_config=VoiceConfig(
            connector=lambda: connector,
            tts_model=StubTTS(),
            stt_model=StubSTT(),
            output_dir=None,
            combine_audio_files=False,
        ),
    )

    reply = await simulator._voice_exchange(
        _VoiceSession(
            connector=connector,
            persona=None,
            started_at=clock.perf_counter(),
        ),
        user_audio,
        [Turn(role="user", content="Hello", audio=user_audio)],
    )

    assert user_audio.start_time == pytest.approx(0.0)
    assert reply.audio is not None
    assert reply.audio.start_time == pytest.approx(0.07)
    assert reply.audio.duration == pytest.approx(0.30)


def test_simulate_real_clock_audio_callback_timeline_and_recording():
    """Wall-clock E2E: Audio callback aligns timeline and stereo WAV."""
    reply_seconds = 0.25

    def _audio_agent(_: Audio) -> Audio:
        return wav_audio(reply_seconds)

    t0 = time.perf_counter()
    cases = ConversationSimulator(
        simulator_model=StaticSimulatorModel(),
        voice_config=VoiceConfig(
            connector=CallbackVoiceConnector(_audio_agent, sample_rate=RATE),
            tts_model=StubTTS(),
            stt_model=StubSTT(),
            output_dir=None,
            combine_audio_files=False,
            record_call=True,
        ),
    ).simulate(
        [ConversationalGolden(scenario="Refund", expected_outcome="Done.")],
        max_user_simulations=2,
    )
    elapsed = time.perf_counter() - t0

    case = cases[0]
    path = case.audio.url if case.audio is not None else None
    assert path is not None and os.path.exists(path)
    try:
        # Real playback pacing must still sleep for both 0.25s replies.
        assert elapsed >= 2 * reply_seconds - 0.02

        entries = build_audio_timeline(case.turns)
        assert [e.role for e in entries] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        u1, a1, u2, a2 = entries
        # Load-invariant onset check: assistant start follows user end by
        # turn.latency_ms (pre-fix bug added an extra +0.25s reply duration).
        a1_latency_ms = case.turns[a1.turn_index].latency_ms
        a2_latency_ms = case.turns[a2.turn_index].latency_ms
        assert a1_latency_ms is not None and a2_latency_ms is not None
        assert a1.start_time - u1.end_time == pytest.approx(
            a1_latency_ms / 1000.0, abs=0.01
        )
        assert a2.start_time - u2.end_time == pytest.approx(
            a2_latency_ms / 1000.0, abs=0.01
        )
        # Turn 2 user must not overlap Turn 1 assistant (pre-fix bug placed
        # a1 at u2.start_time, causing full overlap).
        assert u2.start_time >= a1.end_time - 0.05

        with contextlib.closing(wave.open(path, "rb")) as reader:
            assert reader.getnchannels() == 2
            tape_seconds = reader.getnframes() / reader.getframerate()
        # With CallRecorder's 0.25s jitter threshold, fixed tape spans ~0.50s
        # (~2 * reply_seconds) without phantom reply-length silence.
        assert tape_seconds >= 2 * reply_seconds - 0.05
        assert tape_seconds < elapsed + 0.05
    finally:
        os.unlink(path)
