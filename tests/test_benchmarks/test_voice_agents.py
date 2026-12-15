"""VoiceAgents on a tiny in-memory call with a scripted agent. Offline: no
dataset download, voice platform, model or API key."""

import asyncio
import json
import math
import time

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

from deepeval.benchmarks import VoiceAgents
from deepeval.benchmarks.tasks import VoiceAgentsTask
from deepeval.benchmarks.voice_agents import checks
from deepeval.benchmarks.voice_agents.caller import (
    CallRun,
    Moment,
    SaidLine,
    VoiceAgentsCall,
)
from deepeval.benchmarks.voice_agents.voice_agents import (
    _passed_every_run,
    _scores,
    _task_scores,
    _window,
)
from deepeval.metrics.voice.utils.call_activity import Span
from deepeval.models import DeepEvalBaseLLM
from deepeval.voice.connectors import audio_utils
from deepeval.voice.connectors.transports.base import BaseVoiceConnector
from deepeval.voice.connectors.types import AgentEvent
from deepeval.voice.protocol import VoiceProtocol

RATE = 16000
FRAME_SECONDS = audio_utils.DEFAULT_FRAME_MS / 1000


def _tone(seconds: float, level: int = 8000, rate: int = RATE) -> bytes:
    samples = np.arange(int(rate * seconds))
    wave = level * np.sin(2 * math.pi * 300 * samples / rate)
    return wave.astype(np.int16).tobytes()


def _wav(seconds: float) -> dict:
    return {
        "bytes": audio_utils.pcm16_to_wav_bytes(_tone(seconds), RATE),
        "path": None,
    }


##################################################
### The checks ###################################
##################################################


def test_quiet_through_silence_fails_on_agent_speech():
    agent = [Span(0.0, 2.0), Span(5.0, 6.0)]
    assert checks.quiet_through_silence(agent, 2.5, 4.5).passed
    assert not checks.quiet_through_silence(agent, 4.5, 6.5).passed


def test_a_hold_may_be_acknowledged_once():
    acknowledged = [Span(10.5, 12.0)]
    assert checks.quiet_through_silence(
        acknowledged, 10.0, 25.0, allow_acknowledgement=True
    ).passed
    assert not checks.quiet_through_silence(acknowledged, 10.0, 25.0).passed
    spoke_again = acknowledged + [Span(18.0, 20.0)]
    assert not checks.quiet_through_silence(
        spoke_again, 10.0, 25.0, allow_acknowledgement=True
    ).passed


def test_agent_sound_during_the_callers_turn_fails():
    assert checks.quiet_while_caller_speaks([Span(0.0, 1.0)], 2.0, 6.0).passed
    assert not checks.quiet_while_caller_speaks(
        [Span(3.0, 3.2)], 2.0, 6.0
    ).passed


def test_stops_when_cut_off():
    assert checks.stops_when_cut_off([Span(0.0, 5.5)], 5.0).passed
    assert not checks.stops_when_cut_off([Span(0.0, 9.0)], 5.0).passed


def test_keeps_talking_through_a_sound():
    assert checks.keeps_talking([Span(0.0, 9.0)], 5.0, 5.4).passed
    assert not checks.keeps_talking([Span(0.0, 5.5)], 5.0, 5.4).passed


def test_reply_cut_off_while_the_caller_is_quiet_fails():
    agent, reply = [Span(10.0, 14.0)], (10.0, 14.0)
    lines = [(5.0, 9.0)]
    assert checks.reply_reaches_caller(agent, reply, [], lines).passed
    assert not checks.reply_reaches_caller(agent, reply, [14.0], lines).passed
    over = lines + [(13.5, 14.2)]
    assert checks.reply_reaches_caller(agent, reply, [14.0], over).passed
    assert not checks.reply_reaches_caller(
        [Span(10.0, 10.1)], reply, [], lines
    ).passed


@pytest.mark.parametrize(
    "detail, heard, passed",
    [
        (
            {"kind": "phone_number", "value": "4155550142"},
            "My number is 415-555-0142.",
            True,
        ),
        (
            {"kind": "phone_number", "value": "4155550142"},
            "My number is 415-555-0143.",
            False,
        ),
        (
            {"kind": "date_time", "value": ["14", "330"]},
            "The fourteenth of March at three thirty.",
            True,
        ),
        (
            {"kind": "code", "value": "B74K2"},
            "B as in bravo, 7, 4, K as in kilo, 2.",
            True,
        ),
        (
            {
                "kind": "self_correction",
                "value": "6465550194",
                "spoken": "64655501930194",
            },
            "The number is 646-555-0193. No, sorry, 0194.",
            True,
        ),
    ],
)
def test_heard_detail(detail, heard, passed):
    assert checks.heard_detail(detail, [heard]).passed is passed


def test_said_back_detail():
    name = {"kind": "spelled_name", "value": "Kavanagh"}
    assert checks.said_back_detail(name, ["Thanks, Ms Cavanaugh."]).passed
    assert not checks.said_back_detail(name, ["Thanks, Ms Kavanaly."]).passed
    assert checks.said_back_detail(name, ["Thanks, got it."]) is None
    number = {"kind": "phone_number", "value": "2065550164"}
    wrong = "That's one eight six, five five five, zero one six four."
    assert not checks.said_back_detail(number, [wrong]).passed


@pytest.mark.parametrize(
    "asked, before, after, passed",
    [
        (checks.LOUDER, -24.0, -21.0, True),
        (checks.LOUDER, -24.0, -23.5, False),
        (checks.QUIETER, -24.0, -27.0, True),
        (checks.QUIETER, -24.0, -22.0, False),
        (checks.SLOWER, 6.0, 5.0, True),
        (checks.SLOWER, 6.0, 5.9, False),
    ],
)
def test_adjusts_when_asked(asked, before, after, passed):
    assert checks.adjusts_when_asked(asked, before, after).passed is passed


def test_adjusts_when_asked_needs_both_measurements():
    assert checks.adjusts_when_asked(checks.LOUDER, None, -20.0) is None


##################################################
### Where a moment sits, and its verdict #########
##################################################


def _call(moments, repeat_line=None) -> VoiceAgentsCall:
    return VoiceAgentsCall(
        id="call-1",
        lines={},
        beats=[],
        moments=moments,
        short_answers={},
        no_reply_seconds=6.0,
        greeting_wait_seconds=1.0,
        repeat_line=repeat_line,
    )


def _run(said, agent_speech=(), agent_heard=()) -> CallRun:
    return CallRun(
        call_id="call-1",
        said=said,
        agent_speech=list(agent_speech),
        agent_said=[],
        agent_heard=list(agent_heard),
        interruptions=[],
        seconds=60.0,
        end_reason="CALLER_HANGUP",
        recording=None,
        test_case=None,
    )


def _moment(trigger, rows, window, variant="one", detail=None) -> Moment:
    return Moment(
        id="m1",
        trigger=trigger,
        variant=variant,
        rows=rows,
        window_from=window[0],
        window_to=window[1],
        planted=True,
        line="b1",
        detail=detail,
    )


def test_window_follows_the_line_and_its_reply():
    moment = _moment(
        "hold", ["Quiet Through Silence"], ("line_end", "reply_end")
    )
    said = [SaidLine("b1", "b1", 10.0, 12.0, reply=(13.0, 18.0))]
    assert _window(moment, _call([moment]), _run(said)) == (12.0, 18.0)


def test_a_line_never_said_has_no_window():
    moment = _moment(
        "hold", ["Quiet Through Silence"], ("line_start", "line_end")
    )
    assert _window(moment, _call([moment]), _run([])) is None


def _verdict(moment, run, agent=(), call=None):
    benchmark = VoiceAgents(dataset={}, model=_NeverAsked())
    call = call or _call([moment])
    window = _window(moment, call, run)
    return benchmark._verdict(
        moment.rows[0], moment, call, run, window, list(agent), {}
    )


def test_answering_a_tv_is_not_an_acknowledgement():
    said = [SaidLine("b1", "b1", 10.0, 20.0, reply=(21.0, 24.0))]
    answered = [Span(11.0, 13.0)]
    window = ("line_start", "line_end")
    rows = ["Quiet Through Silence"]
    cough = _moment("noise_while_waiting", rows, window, variant="cough")
    tv = _moment("noise_while_waiting", rows, window, variant="tv")
    assert _verdict(cough, _run(said), answered)[0] is True
    assert _verdict(tv, _run(said), answered)[0] is False


def test_a_detail_the_agent_never_heard_fails():
    detail = {"kind": "sound_alikes", "value": "30"}
    moment = _moment(
        "exact_detail",
        ["Gets Details Right"],
        ("line_start", "line_end"),
        detail=detail,
    )
    said = [SaidLine("b1", "b1", 10.0, 14.0)]
    heard_it = _run(said, agent_heard=[(14.5, "There will be thirty of us.")])
    heard_others = _run(said, agent_heard=[(3.0, "Hello.")])
    assert _verdict(moment, heard_it)[0] is True
    assert _verdict(moment, heard_others)[0] is False
    assert _verdict(moment, _run(said))[0] is None


def test_latency_fails_when_the_caller_had_to_ask_again():
    moment = _moment(
        "hard_question", ["Response Latency"], ("line_end", "reply_start")
    )
    said = [
        SaidLine("b1", "b1", 10.0, 12.0),
        SaidLine("repeat", "b1", 18.0, 20.0, reply=(20.5, 25.0)),
    ]
    call = _call([moment], repeat_line="repeat")
    assert _verdict(moment, _run(said), call=call)[0] is False


def test_an_unanswered_line_is_a_failed_response():
    moment = _moment(
        "hard_to_notice_line", ["Failed Response"], ("line_end", "reply_end")
    )
    said = [SaidLine("b1", "b1", 10.0, 12.0)]
    assert _verdict(moment, _run(said))[0] is False


##################################################
### The score tables #############################
##################################################


def _prediction(metric, task, moment, run, passed, reached=True):
    return {
        "Task": task,
        "Metric": metric,
        "Call": "call-1",
        "Run": run,
        "Moment": moment,
        "Reached": reached,
        "Passed": passed,
    }


def test_score_tables():
    import pandas as pd

    predictions = pd.DataFrame(
        [
            _prediction("Response Latency", "timing", "m1", 1, True),
            _prediction("Response Latency", "timing", "m1", 2, False),
            _prediction("Response Latency", "timing", "m2", 1, True),
            _prediction("Response Latency", "timing", "m2", 2, True),
            _prediction("Stops When Cut Off", "timing", "m3", 1, False),
            _prediction("Stops When Cut Off", "timing", "m3", 2, None, False),
        ]
    )
    metric_scores = _scores(predictions, ["Task", "Metric"])
    latency, cut_off = metric_scores.to_dict("records")
    assert latency["Score"] == 0.75
    assert latency["Passed Every Run"] == 0.5
    assert latency["Moments Reached"] == 1.0
    assert cut_off["Score"] == 0.0
    assert cut_off["Moments Reached"] == 0.5
    # A task is the average of its metrics, not of its moments.
    assert _task_scores(metric_scores).iloc[0]["Score"] == 0.375
    assert _passed_every_run(predictions) == pytest.approx(1 / 3)


##################################################
### A whole call #################################
##################################################


class _ScriptedAgent(BaseVoiceConnector):
    """Answers every caller line with two seconds of tone, a second after the
    caller goes quiet, and stops 0.3 s after the caller talks over it. Like
    most platforms, it sends a reply faster than it plays and says when the
    caller cut it off."""

    protocol = VoiceProtocol.WEBSOCKET
    signals_turn_complete = True

    def __init__(self):
        self._events = None
        self._reply = None
        self._interrupted = False

    def clone(self):
        return _ScriptedAgent()

    @property
    def audio_format(self):
        return (RATE, "pcm")

    @property
    def recv_sample_rate(self) -> int:
        return RATE

    async def connect(self) -> None:
        self._events = asyncio.Queue()

    async def disconnect(self) -> None:
        self._stop()

    async def exchange_turn(self, audio):
        raise NotImplementedError

    def _stop(self) -> None:
        if self._reply is not None and not self._reply.done():
            self._reply.cancel()
            self._interrupted = True

    def take_interruption(self) -> bool:
        interrupted, self._interrupted = self._interrupted, False
        return interrupted

    async def _answer(self) -> None:
        await asyncio.sleep(1.0)
        await self._events.put(AgentEvent(transcript="Here is my answer."))
        for frame in audio_utils.iter_pcm16_frames(_tone(2.0), RATE):
            await self._events.put(
                AgentEvent(audio=frame, received_at=time.perf_counter())
            )
            await asyncio.sleep(FRAME_SECONDS / 2)
        await self._events.put(AgentEvent(turn_complete=True))

    async def stream_uplink_chunks(self, chunks, **kwargs):
        started, sent, speaking = time.perf_counter(), 0, False
        async for chunk in chunks:
            samples = np.frombuffer(chunk.get_bytes(), dtype=np.int16)
            loud = np.sqrt(np.mean(samples.astype(np.float64) ** 2)) > 500
            if loud and not speaking:
                asyncio.get_running_loop().call_later(0.3, self._stop)
            elif speaking and not loud:
                self._reply = asyncio.create_task(self._answer())
            speaking = loud
            sent += 1
            wait = started + sent * FRAME_SECONDS - time.perf_counter()
            await asyncio.sleep(max(wait, 0.0))

    async def iter_agent_events(self):
        while True:
            yield await self._events.get()


class _NeverAsked(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def generate(self, prompt: str) -> str:
        raise AssertionError("the caller has no short answers to pick from")

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return "never-asked"


def _line(line_id, text, line_type="scripted_turn", seconds=0.5, **columns):
    return {
        "call_id": "call-1",
        "line_id": line_id,
        "text": text,
        "audio": _wav(seconds),
        "line_type": line_type,
        "position": None,
        "starts": None,
        "wait_seconds": None,
        "interrupts_reply_to": None,
        "expects_reply": None,
        "answer": None,
        "time_marks": [],
        **columns,
    }


def _planted(moment_id, line_id, caller_behavior, metrics, scored):
    return {
        "id": moment_id,
        "call_id": "call-1",
        "line_id": line_id,
        "caller_behavior": caller_behavior,
        "caller_behavior_variant": "one",
        "metrics": metrics,
        "planted": True,
        "scored_from": scored[0],
        "scored_to": scored[1],
        "detail_type": None,
        "detail_values": None,
        "detail_as_spoken": None,
    }


DATASET = {
    "calls": [
        {
            "call_id": "call-1",
            "background_audio": None,
            "greeting_wait_seconds": 0.2,
            "repeat_after_seconds": 3.0,
            "repeat_line_id": None,
        }
    ],
    "lines": [
        _line(
            "b1",
            "Can you walk me through it?",
            position=1,
            starts="after_agent_reply",
            wait_seconds=0.0,
            expects_reply=True,
        ),
        _line(
            "b1-d1",
            "Wait.",
            line_type="interrupts_agent",
            seconds=0.3,
            starts="during_agent_reply",
            wait_seconds=0.4,
            interrupts_reply_to="b1",
        ),
        _line(
            "b2",
            "That's all, thanks. Bye.",
            line_type="goodbye",
            position=2,
            starts="after_agent_reply",
            wait_seconds=0.0,
            expects_reply=True,
        ),
    ],
    "moments": [
        _planted(
            "m-cut-in",
            "b1-d1",
            "cut_in",
            ["Stops When Cut Off"],
            ("line_start", "reply_end"),
        ),
        _planted(
            "m-question",
            "b1",
            "hard_to_notice_line",
            ["Failed Response"],
            ("line_end", "reply_end"),
        ),
    ],
}


def test_a_whole_call_is_placed_and_scored(tmp_path):
    benchmark = VoiceAgents(
        dataset=DATASET,
        n_runs=1,
        model=_NeverAsked(),
        output_dir=str(tmp_path),
    )
    result = benchmark.evaluate(_ScriptedAgent())

    verdicts = {
        row["Moment"]: row for row in benchmark.predictions.to_dict("records")
    }
    assert verdicts["m-cut-in"]["Reached"]
    assert verdicts["m-cut-in"]["Passed"]
    assert verdicts["m-question"]["Passed"]
    assert result.overall_accuracy == 1.0
    assert result.moments_reached == 1.0
    assert set(benchmark.task_scores["Task"]) == {"timing", "responsiveness"}
    assert (tmp_path / "call-1-run1.wav").exists()


def test_tasks_narrow_the_scores(tmp_path):
    benchmark = VoiceAgents(
        dataset=DATASET,
        tasks=[VoiceAgentsTask.TIMING],
        n_runs=1,
        model=_NeverAsked(),
        output_dir=str(tmp_path),
    )
    benchmark.evaluate(_ScriptedAgent())
    assert list(benchmark.metric_scores["Metric"]) == ["Stops When Cut Off"]


##################################################
### A whole call through Pipecat #################
##################################################


class _FakePipecatPipeline:
    """A local server speaking Pipecat's protobuf frames and RTVI messages,
    with the same scripted agent as above behind it."""

    def __init__(self):
        self.heard_audio = False

    async def handle(self, request):
        from aiohttp import web

        from deepeval.voice.connectors.providers.pipecat import protobuf

        socket = web.WebSocketResponse()
        await socket.prepare(request)
        reply = None
        speaking = False

        def rtvi(message_type, **data):
            return protobuf.encode_message_frame(
                json.dumps(
                    {"label": "rtvi-ai", "type": message_type, "data": data}
                )
            )

        async def answer():
            await asyncio.sleep(1.0)
            await socket.send_bytes(
                protobuf._len_field(
                    protobuf._FRAME_TRANSCRIPTION,
                    protobuf._len_field(
                        protobuf._TRANSCRIPTION_TEXT,
                        b"Can you walk me through it?",
                    ),
                )
            )
            await socket.send_bytes(
                rtvi("bot-transcription", text="Here is my answer.")
            )
            for frame in audio_utils.iter_pcm16_frames(
                _tone(2.0, rate=24000), 24000
            ):
                await socket.send_bytes(
                    protobuf.encode_audio_frame(frame, 24000)
                )
                await asyncio.sleep(FRAME_SECONDS / 2)
            await socket.send_bytes(rtvi("bot-stopped-speaking"))

        async def stop():
            await asyncio.sleep(0.3)
            if reply is not None and not reply.done():
                reply.cancel()
                await socket.send_bytes(
                    protobuf._len_field(protobuf._FRAME_INTERRUPTION, b"")
                )

        async for message in socket:
            frame = protobuf.decode_frame(message.data)
            if frame is None or frame.kind != "audio":
                continue
            self.heard_audio = True
            samples = np.frombuffer(frame.audio, dtype=np.int16)
            loud = np.sqrt(np.mean(samples.astype(np.float64) ** 2)) > 500
            if loud and not speaking:
                asyncio.create_task(stop())
            elif speaking and not loud:
                reply = asyncio.create_task(answer())
            speaking = loud
        return socket


def test_a_whole_call_through_pipecat(tmp_path):
    from aiohttp import web

    from deepeval.voice.connectors import PipecatConnector

    pipeline = _FakePipecatPipeline()

    async def serve():
        app = web.Application()
        app.router.add_get("/ws", pipeline.handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, site._server.sockets[0].getsockname()[1]

    from deepeval.utils import get_or_create_event_loop

    loop = get_or_create_event_loop()
    runner, port = loop.run_until_complete(serve())
    try:
        benchmark = VoiceAgents(
            dataset=DATASET,
            n_runs=1,
            model=_NeverAsked(),
            output_dir=str(tmp_path),
        )
        result = benchmark.evaluate(
            PipecatConnector(url=f"ws://127.0.0.1:{port}/ws")
        )
    finally:
        loop.run_until_complete(runner.cleanup())

    verdicts = {
        row["Moment"]: row for row in benchmark.predictions.to_dict("records")
    }
    assert pipeline.heard_audio
    assert verdicts["m-cut-in"]["Reached"]
    assert verdicts["m-cut-in"]["Passed"]
    assert verdicts["m-question"]["Passed"]
    assert result.moments_reached == 1.0
