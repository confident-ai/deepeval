"""The recorded caller. It rings an agent through a connector, says its lines
in order and tapes the call, noting when every line and every stretch of the
agent's voice really happened."""

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from deepeval.benchmarks.schema import ShortAnswerChoiceSchema
from deepeval.benchmarks.voice_agents.template import (
    NEXT_LINE,
    VoiceAgentsTemplate,
)
from deepeval.metrics.utils import a_generate_with_schema_and_extract
from deepeval.metrics.voice.utils.analysis import get_numpy, rms
from deepeval.metrics.voice.utils.call_activity import (
    SOUND_GAP_SECONDS,
    read_call_recording,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import Audio, AudioChunk, ConversationalTestCase, Turn
from deepeval.voice.connectors import audio_utils
from deepeval.voice.connectors.transports.base import BaseVoiceConnector
from deepeval.voice.recording import CallRecorder

FRAME_SECONDS = audio_utils.DEFAULT_FRAME_MS / 1000
POLL_SECONDS = 0.02
# What an open phone line sounds like when nobody is speaking.
LINE_FLOOR_LEVEL = 10.0
VOICED_LEVEL = 200.0
MIN_SPEECH_SECONDS = 0.05
# The caller never starts sooner than this after the agent's last sound.
SETTLE_SECONDS = 0.7
# With no word from the platform that the agent's turn is over, this much
# quiet says it is.
QUIET_MEANS_DONE_SECONDS = 1.5
MAX_REPLY_SECONDS = 45.0
MAX_SHORT_ANSWERS = 2
GOODBYE_WAIT_SECONDS = 4.0
GOODBYE_REPLY_SECONDS = 10.0
LAST_FRAME_SECONDS = 1.0
BETWEEN_PHRASES_SECONDS = 1.0
# How long a caller who cut the agent off waits for it to answer that.
ANSWER_WAIT_SECONDS = 2.5
STALL_SECONDS = 0.25
PICK_TOO_LATE = "too late"

AT_CONNECT = "when_call_connects"
GOODBYE = "goodbye"
CALLER_HANGUP = "CALLER_HANGUP"
AGENT_HANGUP = "AGENT_HANGUP"


@dataclass
class CallerLine:
    id: str
    text: str
    kind: str
    pcm: bytes
    sample_rate: int
    marks: Dict[str, float] = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate


@dataclass
class Beat:
    id: str
    line: str
    when: str
    expects_reply: bool
    gap: float = 0.0
    delay: float = 0.0
    during_reply: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class Moment:
    id: str
    trigger: str
    variant: str
    rows: List[str]
    window_from: str
    window_to: str
    planted: bool
    line: Optional[str] = None
    detail: Optional[Dict] = None


@dataclass
class VoiceAgentsCall:
    id: str
    lines: Dict[str, CallerLine]
    beats: List[Beat]
    moments: List[Moment]
    short_answers: Dict[str, str]
    no_reply_seconds: float
    greeting_wait_seconds: float
    repeat_line: Optional[str] = None
    background: Optional[bytes] = None
    background_rate: Optional[int] = None


@dataclass
class SaidLine:
    line: str
    beat: Optional[str]
    start: float
    end: float
    over_reply: bool = False
    agent_was_speaking: bool = False
    reply: Optional[Tuple[float, float]] = None


@dataclass
class CallRun:
    call_id: str
    said: List[SaidLine]
    agent_speech: List[Tuple[float, float]]
    agent_said: List[Tuple[float, str]]
    agent_heard: List[Tuple[float, str]]
    interruptions: List[float]
    seconds: float
    end_reason: str
    recording: Optional[str]
    test_case: Optional[ConversationalTestCase]
    # When the caller's line fell behind, and by how much at worst: its audio
    # could not be sent as fast as it is spoken.
    line_stalls: List[Tuple[float, float]] = field(default_factory=list)
    # When this process itself stopped keeping time, and for how long.
    clock_stalls: List[Tuple[float, float]] = field(default_factory=list)
    line_error: Optional[str] = None
    picks: List[Tuple[float, str]] = field(default_factory=list)

    def first(self, line: str) -> Optional[SaidLine]:
        return next((said for said in self.said if said.line == line), None)

    def lines_not_over_reply(self) -> List[SaidLine]:
        return [said for said in self.said if not said.over_reply]


class ShortAnswerPicker:
    """Asks a model whether the caller should give a short answer before its
    next line, for when the agent has just asked it something."""

    def __init__(self, model: DeepEvalBaseLLM, using_native_model: bool):
        self.model = model
        self.using_native_model = using_native_model

    def _accrue_cost(self, cost: float) -> None:
        pass

    def _accrue_tokens(self, input_tokens: int, output_tokens: int) -> None:
        pass

    async def pick(
        self, agent_said: str, next_line: str, short_answers: Dict[str, str]
    ) -> str:
        prompt = VoiceAgentsTemplate.pick_short_answer(
            agent_said, next_line, short_answers
        )
        try:
            return await a_generate_with_schema_and_extract(
                metric=self,
                prompt=prompt,
                schema_cls=ShortAnswerChoiceSchema,
                extract_schema=lambda schema: schema.choice,
                extract_json=lambda data: data["choice"],
            )
        except Exception:
            return NEXT_LINE


@dataclass
class _Saying:
    samples: Any
    sent: int = 0
    started: Optional[float] = None
    ended: Optional[float] = None


class Caller:
    def __init__(
        self,
        call: VoiceAgentsCall,
        connector: BaseVoiceConnector,
        picker: Optional[ShortAnswerPicker] = None,
    ):
        self.call = call
        self.connector = connector
        self.picker = picker
        self._np = get_numpy()
        self._closed = False
        self._end_reason = CALLER_HANGUP
        self._saying: Optional[_Saying] = None
        self._said: List[SaidLine] = []
        self._speech: List[List[float]] = []
        self._unplayed: Deque[List[Any]] = deque()
        self._play_cursor = 0.0
        self._turn_ends: List[float] = []
        self._reply_from = 0.0
        self._agent_said: List[Tuple[float, str]] = []
        self._agent_heard: List[Tuple[float, str]] = []
        self._interruptions: List[float] = []
        self._line_stalls: List[List[float]] = []
        self._line_behind = False
        self._line_error: Optional[str] = None
        self._clock_stalls: List[Tuple[float, float]] = []
        self._picks: List[Tuple[float, str]] = []

    async def run(self) -> CallRun:
        await self.connector.connect()
        self._origin = time.perf_counter()
        # The caller's clips are converted to the wire's rate once rather
        # than frame by frame.
        self._send_rate = self.connector.send_sample_rate
        self._recorder = CallRecorder(self.connector.recv_sample_rate)
        self._recorder.start(self._origin)
        self._clips = {
            line.id: self._at_line_rate(line.pcm, line.sample_rate)
            for line in self.call.lines.values()
        }
        self._background = (
            None
            if self.call.background is None
            else self._at_line_rate(
                self.call.background, self.call.background_rate
            )
        )
        tasks = [
            asyncio.create_task(self._send_line()),
            asyncio.create_task(self._listen()),
            asyncio.create_task(self._watch_clock()),
        ]
        try:
            await self._script()
        finally:
            ended = self._now()
            self._closed = True
            # The line is given a moment to send its last frame, so the
            # socket is not closed on one in flight.
            await asyncio.wait(tasks[:1], timeout=LAST_FRAME_SECONDS)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await self.connector.disconnect()
            except Exception:
                pass
            self._play_agent(ended)
        # Writing the tape and cutting the turns out of it is slow, and other
        # calls are still being timed on this event loop.
        recording = await asyncio.to_thread(self._recorder.finish)
        return await asyncio.to_thread(self._call_run, ended, recording)

    def _now(self) -> float:
        return time.perf_counter() - self._origin

    def _at_line_rate(self, pcm: bytes, sample_rate: int):
        # numpy rather than `resample_pcm16`, which is too slow for whole
        # clips while other calls are being timed.
        np = self._np
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        if sample_rate == self._send_rate or not len(samples):
            return samples
        count = int(round(len(samples) * self._send_rate / sample_rate))
        return np.interp(
            np.linspace(0, len(samples) - 1, count),
            np.arange(len(samples)),
            samples,
        ).astype(np.float32)

    ##################################################
    ### The caller's side of the line ################
    ##################################################

    async def _send_line(self) -> None:
        try:
            await self.connector.stream_uplink_chunks(
                self._frames(), trailing_silence=False
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._line_error = f"{type(error).__name__}: {error}"
            self._agent_hung_up()

    async def _frames(self):
        """The caller's line, frame by frame, for as long as the call lasts.
        It stays open between lines, as a phone does: the background, or
        faint line noise, goes out whenever the caller isn't speaking."""
        np = self._np
        size = int(self._send_rate * FRAME_SECONDS)
        noise = np.random.default_rng(0)
        background_index = 0
        frames_sent = 0
        first_frame_at: Optional[float] = None
        while not self._closed:
            now = self._now()
            if first_frame_at is None:
                first_frame_at = now
            # A frame is timed by how much audio went out before it, which is
            # where the agent hears it. The clock would put a frame that was
            # sent late in the wrong place on the tape.
            sent_at = first_frame_at + frames_sent * FRAME_SECONDS
            frames_sent += 1
            self._note_line_stall(now, now + FRAME_SECONDS - sent_at)
            if self._background is None:
                frame = noise.normal(0.0, LINE_FLOOR_LEVEL, size)
            else:
                index = (background_index + np.arange(size)) % len(
                    self._background
                )
                frame = self._background[index].astype(np.float64)
                background_index += size
            saying = self._saying
            if saying is not None:
                if saying.started is None:
                    saying.started = sent_at
                piece = saying.samples[saying.sent : saying.sent + size]
                frame[: len(piece)] += piece
                saying.sent += len(piece)
                if saying.sent >= len(saying.samples):
                    saying.ended = sent_at + len(piece) / self._send_rate
                    self._saying = None
            pcm = np.clip(frame, -32768, 32767).astype(np.int16).tobytes()
            self._recorder.add(
                "user", pcm, self._send_rate, self._origin + sent_at
            )
            self._tick(now)
            yield AudioChunk.from_bytes(
                pcm, "audio/pcm", sampleRate=self._send_rate, encoding="pcm"
            )

    def _note_line_stall(self, now: float, behind: float) -> None:
        if behind < STALL_SECONDS:
            self._line_behind = False
        elif not self._line_behind:
            self._line_behind = True
            self._line_stalls.append([now, behind])
        else:
            self._line_stalls[-1][1] = max(self._line_stalls[-1][1], behind)

    async def _watch_clock(self) -> None:
        """Notes when this process stops keeping time, so a line that fell
        behind can be told apart from a connection that stopped taking it."""
        while not self._closed:
            before = self._now()
            await asyncio.sleep(POLL_SECONDS)
            late = self._now() - before - POLL_SECONDS
            if late >= STALL_SECONDS:
                self._clock_stalls.append((before, late))

    async def _say(
        self, line: str, beat: Optional[str], over_reply: bool = False
    ) -> Optional[SaidLine]:
        saying = _Saying(samples=self._clips[line])
        speaking = self._speaking(self._now())
        self._saying = saying
        while saying.ended is None and not self._closed:
            await asyncio.sleep(POLL_SECONDS)
        if saying.started is None:
            return None
        said = SaidLine(
            line=line,
            beat=beat,
            start=saying.started,
            end=saying.ended or self._now(),
            over_reply=over_reply,
            agent_was_speaking=speaking,
        )
        self._said.append(said)
        return said

    ##################################################
    ### The agent's side of the line #################
    ##################################################

    async def _listen(self) -> None:
        async for event in self.connector.iter_agent_events():
            at = (event.received_at or time.perf_counter()) - self._origin
            if event.audio:
                self._hear(bytes(event.audio), at)
            if event.transcript:
                said = self._agent_said
                if said and event.transcript.startswith(said[-1][1]):
                    said[-1] = (said[-1][0], event.transcript)
                else:
                    said.append((at, event.transcript))
            if event.provider_transcript:
                self._agent_heard.append((at, event.provider_transcript))
            if event.turn_complete:
                self._turn_ends.append(at)
        self._agent_hung_up()

    def _hear(self, pcm: bytes, at: float) -> None:
        """Queues the agent's audio for when the caller would hear it. Some
        platforms send a reply faster than it plays, so a frame is heard when
        the frames before it have finished, not when it arrived."""
        np = self._np
        rate = self.connector.recv_sample_rate
        start = max(at, self._play_cursor)
        samples = np.frombuffer(pcm, dtype=np.int16)
        self._play_cursor = start + len(samples) / rate
        self._unplayed.append([start, pcm])
        size = int(rate * FRAME_SECONDS)
        for first in range(0, len(samples), size):
            frame = samples[first : first + size]
            if rms(frame) > VOICED_LEVEL:
                self._voiced(
                    start + first / rate, start + (first + len(frame)) / rate
                )

    def _voiced(self, start: float, end: float) -> None:
        speech = self._speech
        if speech and start - speech[-1][1] < SOUND_GAP_SECONDS:
            speech[-1][1] = end
        else:
            speech.append([start, end])

    def _tick(self, now: float) -> None:
        if self.connector.call_ended:
            self._agent_hung_up()
        # Connectors that are told when the caller cut the agent off note it
        # here. The audio already received but not yet played is then never
        # heard, as on a real phone.
        if self.connector.take_interruption():
            self._cut_off(now)
        self._play_agent(now)

    def _play_agent(self, now: float) -> None:
        rate = self.connector.recv_sample_rate
        while self._unplayed and self._unplayed[0][0] <= now:
            start, pcm = self._unplayed[0]
            playable = 2 * int((now - start) * rate)
            played_whole = playable >= len(pcm)
            if played_whole:
                self._unplayed.popleft()
            else:
                later = start + playable / 2 / rate
                self._unplayed[0] = [later, pcm[playable:]]
                pcm = pcm[:playable]
            self._recorder.add("agent", pcm, rate, self._origin + start)
            if not played_whole:
                break

    def _cut_off(self, now: float) -> None:
        self._play_agent(now)
        if self._unplayed or self._speaking(now):
            self._interruptions.append(now)
        self._unplayed.clear()
        self._play_cursor = now
        self._speech = [
            [start, min(end, now)] for start, end in self._speech if start < now
        ]

    def _agent_hung_up(self) -> None:
        if not self._closed:
            self._end_reason = AGENT_HANGUP
            self._closed = True

    def _speaking(self, now: float) -> bool:
        return any(start <= now < end for start, end in self._speech)

    def _speech_after(self, at: float) -> Optional[float]:
        """When the agent is first heard after `at`."""
        for start, end in self._speech:
            if end > at + MIN_SPEECH_SECONDS:
                return max(start, at)
        return None

    def _agent_done(self, now: float, gap: float) -> bool:
        if not self._speech:
            return True
        end = self._speech[-1][1]
        if now < end + max(gap, SETTLE_SECONDS):
            return False
        return self._turn_ended() or now >= end + QUIET_MEANS_DONE_SECONDS

    async def _until(
        self, condition: Callable[[], bool], seconds: float
    ) -> bool:
        deadline = self._now() + seconds
        while not self._closed and self._now() < deadline:
            if condition():
                return True
            await asyncio.sleep(POLL_SECONDS)
        return condition()

    ##################################################
    ### The call #####################################
    ##################################################

    async def _script(self) -> None:
        call = self.call
        if not call.beats or call.beats[0].when != AT_CONNECT:
            await self._until(
                lambda: bool(self._speech), call.greeting_wait_seconds
            )
        for index, beat in enumerate(call.beats):
            if self._closed:
                return
            if beat.when == AT_CONNECT:
                await self._until(
                    lambda: self._now() >= beat.delay, beat.delay + 1.0
                )
            else:
                await self._wait_for_agent(beat.gap)
            next_beat = (
                call.beats[index + 1] if index + 1 < len(call.beats) else None
            )
            await self._exchange(beat.line, beat, next_beat, MAX_SHORT_ANSWERS)

    async def _wait_for_agent(self, gap: float) -> None:
        await self._until(
            lambda: self._agent_done(self._now(), gap), MAX_REPLY_SECONDS
        )

    async def _exchange(
        self,
        line: str,
        beat: Optional[Beat],
        next_beat: Optional[Beat],
        short_answers_left: int,
    ) -> None:
        """Says a line and listens to the agent's reply to it. A caller who
        gets no answer says it again, once. If the reply asks the caller
        something, a short answer may come before the next line."""
        call = self.call
        said = await self._say(line, beat.id if beat else None)
        if said is None or (beat is not None and not beat.expects_reply):
            return
        self._reply_from = said.end
        goodbye = call.lines[line].kind == GOODBYE
        wait = GOODBYE_WAIT_SECONDS if goodbye else call.no_reply_seconds

        def heard() -> bool:
            return self._speech_after(self._reply_from) is not None

        if not await self._until(heard, wait):
            if goodbye:
                return
            again = await self._say(
                call.repeat_line or line, beat.id if beat else None
            )
            if again is None:
                return
            self._reply_from = again.end
            if not await self._until(heard, wait):
                return
        reply_start = self._speech_after(self._reply_from)
        for during, offset in beat.during_reply if beat else ():
            due = reply_start + offset
            await self._until(lambda: self._now() >= due, offset + 1.0)
            # A breath between the agent's phrases is not the end of its reply.
            if await self._until(
                lambda: self._speaking(self._now()), BETWEEN_PHRASES_SECONDS
            ):
                over = await self._say(during, beat.id, over_reply=True)
                if over is not None:
                    await self._hear_answer(over)

        may_answer = (
            self.picker is not None
            and next_beat is not None
            and short_answers_left > 0
            and bool(call.short_answers)
            and not goodbye
        )
        pick: Optional[asyncio.Task] = None
        deadline = self._now() + (
            GOODBYE_REPLY_SECONDS if goodbye else MAX_REPLY_SECONDS
        )
        while not self._closed and self._now() < deadline:
            # Platforms that send a reply faster than it plays have said all
            # of it long before the caller has heard it, so the pick is made
            # while the reply is still playing.
            if may_answer and pick is None and self._turn_ended():
                pick = self._start_pick(said, next_beat)
            if self._agent_done(self._now(), 0.0):
                break
            await asyncio.sleep(POLL_SECONDS)
        if not may_answer or self._closed:
            return
        pick = pick or self._start_pick(said, next_beat)
        if pick is None:
            return
        # The caller's next line is never kept waiting for the pick.
        last_sound = self._speech[-1][1] if self._speech else self._now()
        due = last_sound + max(next_beat.gap, SETTLE_SECONDS)
        try:
            choice = await asyncio.wait_for(pick, max(0.0, due - self._now()))
        except asyncio.TimeoutError:
            choice = PICK_TOO_LATE
        self._picks.append((self._now(), choice))
        if choice not in call.short_answers:
            return
        await self._wait_for_agent(next_beat.gap)
        await self._exchange(
            call.short_answers[choice], None, next_beat, short_answers_left - 1
        )

    async def _hear_answer(self, over: SaidLine) -> None:
        """A caller who spoke over the agent goes on once the agent is talking
        again, or has had its chance to answer and stayed quiet."""

        def answering_or_silent() -> bool:
            now = self._now()
            last_sound = self._speech[-1][1] if self._speech else 0.0
            return now >= over.end + SETTLE_SECONDS and (
                self._speaking(now)
                or now >= max(over.end, last_sound) + ANSWER_WAIT_SECONDS
            )

        await self._until(answering_or_silent, MAX_REPLY_SECONDS)
        self._reply_from = over.end

    def _turn_ended(self) -> bool:
        return any(at > self._reply_from for at in self._turn_ends)

    def _start_pick(
        self, said: SaidLine, next_beat: Beat
    ) -> Optional[asyncio.Task]:
        call = self.call
        agent_said = " ".join(
            text for at, text in self._agent_said if at > said.start
        )
        if not agent_said:
            return None
        answers = {
            key: call.lines[line].text
            for key, line in call.short_answers.items()
        }
        return asyncio.create_task(
            self.picker.pick(
                agent_said, call.lines[next_beat.line].text, answers
            )
        )

    ##################################################
    ### What happened ################################
    ##################################################

    def _call_run(self, seconds: float, recording: Optional[str]) -> CallRun:
        speech = [(start, end) for start, end in self._speech if end > start]
        main = [said for said in self._said if not said.over_reply]
        for index, said in enumerate(main):
            until = main[index + 1].start if index + 1 < len(main) else seconds
            after = [
                (max(start, said.end), min(end, until))
                for start, end in speech
                if end > said.end + MIN_SPEECH_SECONDS and start < until
            ]
            if after:
                said.reply = (after[0][0], after[-1][1])
        by_beat = {said.beat: said for said in main if said.beat}
        for said in self._said:
            if said.over_reply and said.beat in by_beat:
                said.reply = by_beat[said.beat].reply
        run = CallRun(
            call_id=self.call.id,
            said=self._said,
            agent_speech=speech,
            agent_said=self._agent_said,
            agent_heard=self._agent_heard,
            interruptions=self._interruptions,
            seconds=seconds,
            end_reason=self._end_reason,
            recording=recording,
            test_case=None,
            line_stalls=[(at, behind) for at, behind in self._line_stalls],
            clock_stalls=self._clock_stalls,
            line_error=self._line_error,
            picks=self._picks,
        )
        if recording is not None:
            run.test_case = self._test_case(run, main)
        return run

    def _test_case(
        self, run: CallRun, main: List[SaidLine]
    ) -> ConversationalTestCase:
        """The call as the metrics read it: the stereo tape, a turn per caller
        line, and a turn for what the agent said between one line and the
        next, each with its own audio and place on the call."""
        recording = Audio(url=run.recording)
        channels = read_call_recording(recording)
        starts = [said.start for said in main] + [run.seconds]
        turns: List[Tuple[float, Turn]] = []
        for said in run.said:
            line = self.call.lines[said.line]
            wav = audio_utils.pcm16_to_wav_bytes(line.pcm, line.sample_rate)
            turns.append(
                (
                    said.start,
                    Turn(
                        role="user",
                        content=line.text,
                        audio=Audio.from_bytes(
                            wav,
                            "audio/wav",
                            encoding="wav",
                            start_time=said.start,
                        ),
                    ),
                )
            )
        for window_start, window_end in zip([0.0] + starts[:-1], starts):
            spoken = [
                (start, end)
                for start, end in run.agent_speech
                if window_start <= start < window_end
            ]
            if not spoken:
                continue
            start, end = spoken[0][0], spoken[-1][1]
            audio = None
            if channels is not None:
                _, agent, rate = channels
                clip = agent[int(start * rate) : int(end * rate)]
                audio = Audio.from_bytes(
                    audio_utils.pcm16_to_wav_bytes(
                        self._np.ascontiguousarray(clip)
                        .astype(self._np.int16)
                        .tobytes(),
                        rate,
                    ),
                    "audio/wav",
                    encoding="wav",
                    start_time=start,
                )
            content = " ".join(
                text
                for at, text in run.agent_said
                if window_start < at <= window_end
            )
            turns.append(
                (start, Turn(role="assistant", content=content, audio=audio))
            )
        turns.sort(key=lambda timed: timed[0])
        return ConversationalTestCase(
            turns=[turn for _, turn in turns],
            audio=recording,
            metadata={"end_reason": run.end_reason},
        )
