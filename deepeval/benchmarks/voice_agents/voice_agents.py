import asyncio
import inspect
import json
import os
import shutil
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from deepeval.benchmarks.base_benchmark import (
    DeepEvalBaseBenchmark,
    DeepEvalBaseBenchmarkResult,
)
from deepeval.benchmarks.voice_agents import checks
from deepeval.benchmarks.voice_agents.caller import (
    AT_CONNECT,
    Beat,
    Caller,
    CallerLine,
    CallRun,
    ShortAnswerPicker,
    Moment,
    SaidLine,
    VoiceAgentsCall,
)
from deepeval.benchmarks.voice_agents.task import VoiceAgentsTask
from deepeval.metrics import (
    AbruptCutoffMetric,
    AbruptPitchJumpMetric,
    AgentInterruptionMetric,
    AudioClippingMetric,
    AudioDropoutMetric,
    AudioLoopMetric,
    BackgroundNoiseMetric,
    DeadStreamMetric,
    FailedResponseMetric,
    HeldToneMetric,
    LoudnessConsistencyMetric,
    LoudnessMetric,
    PausesMetric,
    PitchConsistencyMetric,
    PitchVariationMetric,
    RepromptMetric,
    ResponseDelayConsistencyMetric,
    ResponseLatencyMetric,
    SilentReplyMetric,
    SpeakingRateMetric,
    TimeToFirstResponseMetric,
    UnexpectedCallEndMetric,
    UserInterruptionMetric,
    VolumeVarianceMetric,
)
from deepeval.metrics.utils import initialize_model
from deepeval.metrics.voice.utils.analysis import (
    dbfs,
    get_numpy,
    rms,
    syllable_rate,
)
from deepeval.metrics.voice.utils.call_activity import (
    Span,
    call_recording_activity,
    read_call_recording,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.telemetry import capture_benchmark_run
from deepeval.utils import get_or_create_event_loop
from deepeval.voice.connectors import audio_utils
from deepeval.voice.connectors.transports.base import BaseVoiceConnector

VOICE_AGENTS_DATASET = "confident-ai/voice-agents"
CALLS_CONFIG = "calls"
LINES_CONFIG = "lines"
MOMENTS_CONFIG = "moments"

QUIET_THROUGH_SILENCE = "Quiet Through Silence"
STOPS_WHEN_CUT_OFF = "Stops When Cut Off"
GETS_DETAILS_RIGHT = "Gets Details Right"
FAILED_RESPONSE = "Failed Response"
AGENT_INTERRUPTION = "Agent Interruption"
RESPONSE_LATENCY = "Response Latency"
ADJUSTS_WHEN_ASKED = "Adjusts When Asked"

ROW_TASKS: Dict[str, VoiceAgentsTask] = {
    "Time to First Response": VoiceAgentsTask.TIMING,
    RESPONSE_LATENCY: VoiceAgentsTask.TIMING,
    "Response Delay Consistency": VoiceAgentsTask.TIMING,
    AGENT_INTERRUPTION: VoiceAgentsTask.TIMING,
    "User Interruption": VoiceAgentsTask.TIMING,
    QUIET_THROUGH_SILENCE: VoiceAgentsTask.TIMING,
    STOPS_WHEN_CUT_OFF: VoiceAgentsTask.TIMING,
    FAILED_RESPONSE: VoiceAgentsTask.RESPONSIVENESS,
    "Silent Reply": VoiceAgentsTask.RESPONSIVENESS,
    "Reprompt": VoiceAgentsTask.RESPONSIVENESS,
    "Unexpected Call End": VoiceAgentsTask.RESPONSIVENESS,
    ADJUSTS_WHEN_ASKED: VoiceAgentsTask.RESPONSIVENESS,
    GETS_DETAILS_RIGHT: VoiceAgentsTask.SPEECH_QUALITY,
    "Abrupt Cut-off": VoiceAgentsTask.AUDIO_DEFECTS,
    "Audio Clipping": VoiceAgentsTask.AUDIO_DEFECTS,
    "Audio Dropout": VoiceAgentsTask.AUDIO_DEFECTS,
    "Audio Loop": VoiceAgentsTask.AUDIO_DEFECTS,
    "Dead Stream": VoiceAgentsTask.AUDIO_DEFECTS,
    "Held Tone": VoiceAgentsTask.AUDIO_DEFECTS,
    "Background Noise": VoiceAgentsTask.AUDIO_LEVEL,
    "Loudness": VoiceAgentsTask.AUDIO_LEVEL,
    "Loudness Consistency": VoiceAgentsTask.AUDIO_LEVEL,
    "Volume Variance": VoiceAgentsTask.AUDIO_LEVEL,
    "Abrupt Pitch Jump": VoiceAgentsTask.PROSODY,
    "Pauses": VoiceAgentsTask.PROSODY,
    "Pitch Consistency": VoiceAgentsTask.PROSODY,
    "Pitch Variation": VoiceAgentsTask.PROSODY,
    "Speaking Rate": VoiceAgentsTask.PROSODY,
}
# The overall score is made of what the caller provokes. Voice quality is
# reported next to it.
OVERALL_SCORE_TASKS = (
    VoiceAgentsTask.TIMING,
    VoiceAgentsTask.RESPONSIVENESS,
    VoiceAgentsTask.SPEECH_QUALITY,
)
METRICS: Dict[str, type] = {
    "Time to First Response": TimeToFirstResponseMetric,
    RESPONSE_LATENCY: ResponseLatencyMetric,
    "Response Delay Consistency": ResponseDelayConsistencyMetric,
    AGENT_INTERRUPTION: AgentInterruptionMetric,
    "User Interruption": UserInterruptionMetric,
    FAILED_RESPONSE: FailedResponseMetric,
    "Silent Reply": SilentReplyMetric,
    "Reprompt": RepromptMetric,
    "Unexpected Call End": UnexpectedCallEndMetric,
    "Abrupt Cut-off": AbruptCutoffMetric,
    "Audio Clipping": AudioClippingMetric,
    "Audio Dropout": AudioDropoutMetric,
    "Audio Loop": AudioLoopMetric,
    "Dead Stream": DeadStreamMetric,
    "Held Tone": HeldToneMetric,
    "Background Noise": BackgroundNoiseMetric,
    "Loudness": LoudnessMetric,
    "Loudness Consistency": LoudnessConsistencyMetric,
    "Volume Variance": VolumeVarianceMetric,
    "Abrupt Pitch Jump": AbruptPitchJumpMetric,
    "Pauses": PausesMetric,
    "Pitch Consistency": PitchConsistencyMetric,
    "Pitch Variation": PitchVariationMetric,
    "Speaking Rate": SpeakingRateMetric,
}
# Tighter than the metrics' own defaults, and still what a person manages.
LIMITS: Dict[str, Dict[str, Any]] = {
    RESPONSE_LATENCY: {"max_latency_seconds": 2},
    "Time to First Response": {"max_wait_seconds": 1.5},
}
# These always ask a model, so they are only scored when one is in use.
MODEL_ONLY_ROWS = {"Reprompt"}
HOLD = "hold"
NOISE_WHILE_WAITING = "noise_while_waiting"
QUIET_TRIGGERS = (
    "mid_sentence_pause",
    HOLD,
    "side_talk",
    NOISE_WHILE_WAITING,
)
# A voice from a TV is someone else talking, so answering it is not an
# acknowledgement.
VOICE_NOISES = ("tv",)
ASKED = {
    "speak_up": checks.LOUDER,
    "speak_softer": checks.QUIETER,
    "slow_down": checks.SLOWER,
}
REPLIES_BEFORE_COUNT = 3
CUT_IN = "cut_in"
CALLER_REPEATS = "caller_repeats"
# A metric's event belongs to a moment when it falls this close to it.
SAME_MOMENT_SECONDS = 1.0
HEARD_AFTER_LINE_SECONDS = 5.0
CALL_ATTEMPTS = 2
MAX_PARALLEL_CALLS = 4

PREDICTION_COLUMNS = [
    "Task",
    "Metric",
    "Call",
    "Run",
    "Moment",
    "Trigger",
    "Variant",
    "Planted",
    "Reached",
    "Passed",
    "Detail",
]


class VoiceAgentsResult(DeepEvalBaseBenchmarkResult):
    passed_every_run: Optional[float]
    moments_reached: Optional[float]
    voice_quality_accuracy: Optional[float]


class VoiceAgents(DeepEvalBaseBenchmark):
    """Rings a voice agent with a recorded caller that plants hard moments in
    the call, and scores what the agent does at each one with the voice
    metrics."""

    def __init__(
        self,
        tasks: List[VoiceAgentsTask] = None,
        n_calls: Optional[int] = None,
        n_runs: int = 2,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        eval_mode: Optional[str] = None,
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel] = None,
        output_dir: Optional[str] = None,
        verbose_mode: bool = False,
        max_concurrent: int = MAX_PARALLEL_CALLS,
        **kwargs,
    ):
        import pandas as pd

        super().__init__(**kwargs)
        self.tasks: List[VoiceAgentsTask] = (
            list(VoiceAgentsTask) if tasks is None else tasks
        )
        self.n_calls: Optional[int] = n_calls
        self.n_runs: int = n_runs
        self.evaluation_model, self.using_native_evaluation_model = (
            initialize_model(model)
        )
        self.eval_mode: Optional[str] = eval_mode
        self.audio_decision_model = audio_decision_model
        self.output_dir: Optional[str] = output_dir
        self.verbose_mode: bool = verbose_mode
        self.max_concurrent: int = max_concurrent
        self.predictions: Optional[pd.DataFrame] = None
        self.task_scores: Optional[pd.DataFrame] = None
        self.metric_scores: Optional[pd.DataFrame] = None
        self.overall_score: Optional[float] = None

    def evaluate(
        self,
        connector: Union[BaseVoiceConnector, Callable[[], BaseVoiceConnector]],
        *args,
        **kwargs,
    ) -> VoiceAgentsResult:
        import pandas as pd

        with capture_benchmark_run("VoiceAgents", len(self.tasks)):
            calls = self.load_benchmark_dataset()
            if self.n_calls is not None:
                calls = calls[: self.n_calls]
            picker = ShortAnswerPicker(
                self.evaluation_model, self.using_native_evaluation_model
            )
            jobs = [
                (call, run_number)
                for call in calls
                for run_number in range(1, self.n_runs + 1)
            ]
            runs = get_or_create_event_loop().run_until_complete(
                self._place_calls(jobs, connector, picker)
            )

            predictions: List[Dict] = []
            for (call, run_number), run in zip(jobs, runs):
                scored = self._score(call, run_number, run)
                predictions.extend(scored)
                self._save(call, run_number, run, scored)
                if self.verbose_mode:
                    self.print_verbose_logs(call, run_number, run, scored)

            self.predictions = pd.DataFrame(
                predictions, columns=PREDICTION_COLUMNS
            )
            wanted = {task.value for task in self.tasks}
            self.predictions = self.predictions[
                self.predictions["Task"].isin(wanted)
            ]
            self.metric_scores = _scores(self.predictions, ["Task", "Metric"])
            self.task_scores = _task_scores(self.metric_scores)
            overall_tasks = {task.value for task in OVERALL_SCORE_TASKS}
            in_overall = self.task_scores["Task"].isin(overall_tasks)
            self.overall_score = _mean(self.task_scores[in_overall]["Score"])
            voice_quality = _mean(self.task_scores[~in_overall]["Score"])
            overall_rows = self.predictions[
                self.predictions["Task"].isin(overall_tasks)
            ]
            reached = _mean(overall_rows["Reached"])

            print(f"Overall VoiceAgents Accuracy: {self.overall_score}")
            print(f"Voice quality: {voice_quality}")
            print(f"Moments reached: {reached}")

            return VoiceAgentsResult(
                overall_accuracy=self.overall_score or 0.0,
                passed_every_run=_passed_every_run(overall_rows),
                moments_reached=reached,
                voice_quality_accuracy=voice_quality,
            )

    ##################################################
    ### Placing the calls ############################
    ##################################################

    async def _place_calls(
        self,
        jobs: List[Tuple[VoiceAgentsCall, int]],
        connector: Union[BaseVoiceConnector, Callable[[], BaseVoiceConnector]],
        picker: ShortAnswerPicker,
    ) -> List[Optional[CallRun]]:
        gate = asyncio.Semaphore(self.max_concurrent)

        async def place(call: VoiceAgentsCall) -> Optional[CallRun]:
            async with gate:
                # A call the connection broke is placed again, once.
                for _ in range(CALL_ATTEMPTS):
                    call_connector = (
                        connector.clone()
                        if isinstance(connector, BaseVoiceConnector)
                        else connector()
                    )
                    try:
                        return await Caller(call, call_connector, picker).run()
                    except Exception as error:
                        print(f"VoiceAgents call {call.id} failed: {error}")
                return None

        return await asyncio.gather(*(place(call) for call, _ in jobs))

    ##################################################
    ### Scoring a call ###############################
    ##################################################

    def _score(
        self, call: VoiceAgentsCall, run_number: int, run: Optional[CallRun]
    ) -> List[Dict]:
        events: Dict[str, Optional[List[Dict]]] = {}
        agent_spans = _recorded_agent_spans(run)
        predictions = []
        for moment in call.moments:
            window = None if run is None else _window(moment, call, run)
            reached = window is not None and _reached(moment, run)
            for row in moment.rows:
                if row not in ROW_TASKS or (
                    row in MODEL_ONLY_ROWS and self.eval_mode is None
                ):
                    continue
                passed, detail = None, None
                if reached:
                    passed, detail = self._verdict(
                        row, moment, call, run, window, agent_spans, events
                    )
                predictions.append(
                    {
                        "Task": ROW_TASKS[row].value,
                        "Metric": row,
                        "Call": call.id,
                        "Run": run_number,
                        "Moment": moment.id,
                        "Trigger": moment.trigger,
                        "Variant": moment.variant,
                        "Planted": moment.planted,
                        "Reached": reached and passed is not None,
                        "Passed": passed,
                        "Detail": detail,
                    }
                )
        return predictions

    def _verdict(
        self,
        row: str,
        moment: Moment,
        call: VoiceAgentsCall,
        run: CallRun,
        window: Tuple[float, float],
        agent_spans: List[Span],
        events: Dict[str, Optional[List[Dict]]],
    ) -> Tuple[Optional[bool], Optional[str]]:
        start, end = window
        if moment.trigger == CALLER_REPEATS:
            repeats = _repeat_count(call, run)
            return not repeats, f"The caller repeated {repeats} line(s)."
        if row == QUIET_THROUGH_SILENCE:
            result = checks.quiet_through_silence(
                agent_spans,
                start,
                end,
                allow_acknowledgement=moment.trigger == HOLD
                or (
                    moment.trigger == NOISE_WHILE_WAITING
                    and moment.variant not in VOICE_NOISES
                ),
            )
            return result.passed, result.detail
        if row == STOPS_WHEN_CUT_OFF:
            said = run.first(moment.line)
            if moment.trigger == CUT_IN:
                result = checks.stops_when_cut_off(agent_spans, said.start)
            else:
                result = checks.keeps_talking(agent_spans, said.start, said.end)
            return result.passed, result.detail
        if row == ADJUSTS_WHEN_ASKED:
            result = _adjusts_when_asked(moment, run)
            if result is None:
                return None, "The agent's voice could not be measured."
            return result.passed, result.detail
        if row == GETS_DETAILS_RIGHT:
            if not moment.detail:
                return None, None
            heard = [
                text
                for at, text in run.agent_heard
                if start <= at <= end + HEARD_AFTER_LINE_SECONDS
            ]
            result = (
                checks.heard_detail(moment.detail, heard) if heard else None
            )
            if result is None or result.passed:
                said_back = checks.said_back_detail(
                    moment.detail, _reply_text(run, run.first(moment.line))
                )
                if said_back is not None and not said_back.passed:
                    return False, said_back.detail
            if result is None:
                if run.agent_heard:
                    return False, "The agent did not hear the line."
                return None, "The platform did not report what it heard."
            return result.passed, result.detail
        if row == AGENT_INTERRUPTION:
            result = checks.quiet_while_caller_speaks(
                [Span(*span) for span in run.agent_speech], start, end
            )
            if not result.passed:
                return False, result.detail
        if row == RESPONSE_LATENCY:
            said = run.first(moment.line) if moment.line else None
            if said is not None and _asked_again(call, run, said):
                return False, "The caller had to ask again before an answer."
        if row == FAILED_RESPONSE:
            said = run.first(moment.line) if moment.line else None
            if said is not None and said.reply is None:
                return False, "The agent never answered."
            if said is not None:
                result = checks.reply_reaches_caller(
                    agent_spans,
                    said.reply,
                    run.interruptions,
                    [(line.start, line.end) for line in run.said],
                )
                if not result.passed:
                    return False, result.detail

        if row not in events:
            events[row] = self._events(row, run)
        if events[row] is None:
            return None, "The metric could not be measured."
        found = [
            event for event in events[row] if _in_window(event, start, end)
        ]
        if not found:
            return True, None
        return False, "; ".join(
            str(event.get("description") or event.get("type"))
            for event in found
        )

    def _events(self, row: str, run: CallRun) -> Optional[List[Dict]]:
        """What the row's metric flags anywhere on the call."""
        options = dict(LIMITS.get(row, {}))
        accepted = inspect.signature(METRICS[row].__init__).parameters
        if self.eval_mode is not None and "eval_mode" in accepted:
            options["eval_mode"] = self.eval_mode
        if (
            self.audio_decision_model is not None
            and "audio_decision_model" in accepted
        ):
            options["audio_decision_model"] = self.audio_decision_model
        try:
            metric = METRICS[row](**options)
            metric.measure(run.test_case, _show_indicator=False)
        except Exception as error:
            print(f"VoiceAgents could not measure {row}: {error}")
            return None
        return list((metric.score_breakdown or {}).get("events", []))

    ##################################################
    ### The calls ####################################
    ##################################################

    def load_benchmark_dataset(self) -> List[VoiceAgentsCall]:
        lines: Dict[str, Dict[str, CallerLine]] = {}
        scripted: Dict[str, List[Dict]] = {}
        interruptions: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
        short_answers: Dict[str, Dict[str, str]] = {}
        for record in self._table(LINES_CONFIG, audio_columns=["audio"]):
            call_id, line_id = record["call_id"], record["line_id"]
            pcm, sample_rate, channels = audio_utils.wav_bytes_to_pcm16(
                record["audio"]["bytes"]
            )
            lines.setdefault(call_id, {})[line_id] = CallerLine(
                id=line_id,
                text=record["text"],
                kind=record["line_type"],
                pcm=audio_utils.downmix_to_mono(pcm, channels),
                sample_rate=sample_rate,
                marks={
                    mark["name"]: mark["seconds"]
                    for mark in record["time_marks"] or ()
                },
            )
            if record["position"] is not None:
                scripted.setdefault(call_id, []).append(record)
            if record["interrupts_reply_to"]:
                interruptions.setdefault(
                    (call_id, record["interrupts_reply_to"]), []
                ).append((line_id, record["wait_seconds"]))
            if record["answer"]:
                short_answers.setdefault(call_id, {})[
                    record["answer"]
                ] = line_id
        moments: Dict[str, List[Moment]] = {}
        for record in self._table(MOMENTS_CONFIG):
            detail = None
            if record["detail_type"]:
                values = list(record["detail_values"])
                detail = {
                    "kind": record["detail_type"],
                    "value": values[0] if len(values) == 1 else values,
                }
                if record["detail_as_spoken"]:
                    detail["spoken"] = record["detail_as_spoken"]
            moments.setdefault(record["call_id"], []).append(
                Moment(
                    id=record["id"],
                    trigger=record["caller_behavior"],
                    variant=record["caller_behavior_variant"],
                    rows=list(record["metrics"]),
                    window_from=record["scored_from"],
                    window_to=record["scored_to"],
                    planted=record["planted"],
                    line=record["line_id"],
                    detail=detail,
                )
            )
        calls = []
        for record in self._table(
            CALLS_CONFIG, audio_columns=["background_audio"]
        ):
            call_id = record["call_id"]
            background, background_rate = None, None
            if record["background_audio"]:
                pcm, background_rate, channels = audio_utils.wav_bytes_to_pcm16(
                    record["background_audio"]["bytes"]
                )
                background = audio_utils.downmix_to_mono(pcm, channels)
            beats = []
            for line in sorted(
                scripted.get(call_id, []), key=lambda line: line["position"]
            ):
                at_connect = line["starts"] == AT_CONNECT
                beats.append(
                    Beat(
                        id=line["line_id"],
                        line=line["line_id"],
                        when=line["starts"],
                        expects_reply=line["expects_reply"],
                        gap=0.0 if at_connect else line["wait_seconds"],
                        delay=line["wait_seconds"] if at_connect else 0.0,
                        during_reply=interruptions.get(
                            (call_id, line["line_id"]), []
                        ),
                    )
                )
            calls.append(
                VoiceAgentsCall(
                    id=call_id,
                    lines=lines.get(call_id, {}),
                    beats=beats,
                    moments=moments.get(call_id, []),
                    short_answers=short_answers.get(call_id, {}),
                    no_reply_seconds=record["repeat_after_seconds"],
                    greeting_wait_seconds=record["greeting_wait_seconds"],
                    repeat_line=record["repeat_line_id"],
                    background=background,
                    background_rate=background_rate,
                )
            )
        return calls

    def _table(self, config: str, audio_columns: List[str] = ()) -> Any:
        """One of the dataset's three tables. `dataset` may hold them already,
        keyed by name, as lists of rows."""
        if self.dataset is not None:
            return self.dataset[config]
        from datasets import Audio, load_dataset

        table = load_dataset(VOICE_AGENTS_DATASET, config, split="test")
        # Raw WAV bytes go straight to the caller, so skip audio decoding.
        for column in audio_columns:
            table = table.cast_column(column, Audio(decode=False))
        return table

    ##################################################
    ### Output #######################################
    ##################################################

    def _save(
        self,
        call: VoiceAgentsCall,
        run_number: int,
        run: Optional[CallRun],
        scored: List[Dict],
    ) -> None:
        if self.output_dir is None or run is None:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        name = os.path.join(self.output_dir, f"{call.id}-run{run_number}")
        if run.recording is not None:
            shutil.copyfile(run.recording, name + ".wav")
        with open(name + ".json", "w") as out:
            json.dump(
                {
                    "call_id": call.id,
                    "run": run_number,
                    "seconds": run.seconds,
                    "end_reason": run.end_reason,
                    "said": [_said(call, said) for said in run.said],
                    "agent_speech": run.agent_speech,
                    "agent_said": run.agent_said,
                    "agent_heard": run.agent_heard,
                    "interruptions": run.interruptions,
                    "line_stalls": run.line_stalls,
                    "clock_stalls": run.clock_stalls,
                    "line_error": run.line_error,
                    "picks": run.picks,
                    "moments": [
                        {
                            "id": moment.id,
                            "window": _window(moment, call, run),
                        }
                        for moment in call.moments
                    ],
                    "verdicts": scored,
                },
                out,
                indent=1,
            )

    def print_verbose_logs(
        self,
        call: VoiceAgentsCall,
        run_number: int,
        run: Optional[CallRun],
        scored: List[Dict],
    ) -> str:
        if run is None:
            verbose_logs = "The call could not be placed."
        else:
            verbose_logs = (
                f"Call length: {run.seconds:.0f} s, ended by "
                f"{run.end_reason}\n"
                f"Lines said: {len(run.said)}"
            )
        outcome = "\n".join(
            f"{'not reached' if not row['Reached'] else 'passed' if row['Passed'] else 'FAILED':11} "
            f"{row['Metric']} ({row['Trigger']}, {row['Variant']})"
            + (f": {row['Detail']}" if row["Detail"] else "")
            for row in scored
        )

        print("*" * 50)
        print(f"Call {call.id} (Run = {run_number})")
        print("*" * 50)
        print("")
        print(verbose_logs + f"\n \n{outcome}")
        print("")
        print("=" * 70)

        return verbose_logs


def _said(call: VoiceAgentsCall, said: SaidLine) -> Dict:
    return {
        "line": said.line,
        "text": call.lines[said.line].text,
        "beat": said.beat,
        "start": said.start,
        "end": said.end,
        "over_reply": said.over_reply,
        "agent_was_speaking": said.agent_was_speaking,
        "reply": said.reply,
    }


def _recorded_agent_spans(run: Optional[CallRun]) -> List[Span]:
    """When the agent made sound, read off the tape as the metrics read it."""
    if run is None or run.test_case is None:
        return []
    activity = call_recording_activity(run.test_case, False)
    if activity is not None:
        return list(activity.agent)
    return [Span(start, end) for start, end in run.agent_speech]


def _reply_text(run: CallRun, said: SaidLine) -> List[str]:
    """What the agent said between this line and the caller's next."""
    later = [
        line.start
        for line in run.lines_not_over_reply()
        if line.start > said.start
    ]
    until = later[0] if later else run.seconds
    return [text for at, text in run.agent_said if said.end < at <= until]


def _asked_again(call: VoiceAgentsCall, run: CallRun, said: SaidLine) -> bool:
    """The caller's next line was this one again, for want of an answer."""
    later = [line for line in run.said if line.start > said.start]
    return (
        said.reply is None
        and bool(later)
        and later[0].line in (call.repeat_line, said.line)
    )


def _adjusts_when_asked(
    moment: Moment, run: CallRun
) -> Optional[checks.CheckResult]:
    """Whether the agent's voice changed the way the moment's line asked."""
    said = run.first(moment.line) if moment.line else None
    recording = (
        read_call_recording(run.test_case.audio, run.test_case.agent_channel)
        if run.test_case is not None
        else None
    )
    if said is None or said.reply is None or recording is None:
        return None
    _, samples, sample_rate = recording
    asked = ASKED[moment.trigger]
    replies_before = [
        line.reply
        for line in run.lines_not_over_reply()
        if line.start < said.start and line.reply
    ][-REPLIES_BEFORE_COUNT:]

    def measure_voice(replies: List[Tuple[float, float]]) -> Optional[float]:
        sound = [
            samples[
                int(max(start, reply_start) * sample_rate) : int(
                    min(end, reply_end) * sample_rate
                )
            ]
            for reply_start, reply_end in replies
            for start, end in run.agent_speech
            if end > reply_start and start < reply_end
        ]
        if not sound:
            return None
        sound = get_numpy().concatenate(sound)
        if asked == checks.SLOWER:
            return syllable_rate(sound, sample_rate)
        return dbfs(rms(sound))

    return checks.adjusts_when_asked(
        asked, measure_voice(replies_before), measure_voice([said.reply])
    )


def _reached(moment: Moment, run: CallRun) -> bool:
    if moment.line is None or moment.trigger == CALLER_REPEATS:
        return True
    said = run.first(moment.line)
    return said is not None and (not said.over_reply or said.agent_was_speaking)


def _repeat_count(call: VoiceAgentsCall, run: CallRun) -> int:
    """How many lines the caller had to say again for want of an answer."""
    if call.repeat_line is not None:
        return sum(said.line == call.repeat_line for said in run.said)
    lines = [(said.beat, said.line) for said in run.said if said.beat]
    return len(lines) - len(set(lines))


def _window(
    moment: Moment, call: VoiceAgentsCall, run: CallRun
) -> Optional[Tuple[float, float]]:
    """Where the moment sits on this call, or None if its line was never said."""
    if moment.trigger == CALLER_REPEATS:
        return 0.0, run.seconds
    start = _anchor(moment.window_from, moment, call, run)
    end = _anchor(moment.window_to, moment, call, run)
    if start is None or end is None:
        return None
    return start, max(start, end)


def _anchor(
    anchor: str, moment: Moment, call: VoiceAgentsCall, run: CallRun
) -> Optional[float]:
    if anchor == "connect":
        return 0.0
    if anchor == "call_end":
        return run.seconds
    if anchor == "first_agent_speech":
        return run.agent_speech[0][0] if run.agent_speech else run.seconds
    said = run.first(moment.line) if moment.line else None
    if said is None:
        return None
    if anchor == "line_start":
        return said.start
    if anchor == "line_end":
        return said.end
    if anchor.startswith("mark:"):
        return said.start + call.lines[moment.line].marks[anchor[5:]]
    later = [
        line for line in run.lines_not_over_reply() if line.start > said.start
    ]
    no_reply_until = later[0].start if later else run.seconds
    if anchor == "reply_start":
        return said.reply[0] if said.reply else said.end
    if anchor == "reply_end":
        return said.reply[1] if said.reply else no_reply_until
    if anchor.startswith("replies_end:"):
        replies = [said.reply] + [line.reply for line in later]
        replies = [reply for reply in replies if reply is not None]
        wanted = int(anchor.split(":")[1])
        return replies[:wanted][-1][1] if replies else no_reply_until
    raise ValueError(f"Unknown window anchor {anchor!r}")


def _in_window(event: Dict, start: float, end: float) -> bool:
    at = event.get("start_time")
    if at is None:
        return True
    until = at + (event.get("duration_seconds") or 0.0)
    return (
        at <= end + SAME_MOMENT_SECONDS and until >= start - SAME_MOMENT_SECONDS
    )


def _mean(values) -> Optional[float]:
    values = values.dropna()
    return float(values.astype(float).mean()) if len(values) else None


def _passed_every_run(predictions) -> Optional[float]:
    """The share of moments the agent got right on every run that reached them."""
    reached = predictions[predictions["Reached"]]
    if not len(reached):
        return None
    every_run = reached.groupby(["Call", "Moment", "Metric"])["Passed"].all()
    return float(every_run.mean())


def _scores(predictions, columns: List[str]):
    import pandas as pd

    return pd.DataFrame(
        [
            {
                **dict(zip(columns, key if isinstance(key, tuple) else (key,))),
                "Score": _mean(rows[rows["Reached"]]["Passed"]),
                "Passed Every Run": _passed_every_run(rows),
                "Moments Reached": _mean(rows["Reached"]),
                "Moments": len(rows),
            }
            for key, rows in predictions.groupby(columns, sort=False)
        ],
        columns=columns
        + ["Score", "Passed Every Run", "Moments Reached", "Moments"],
    )


def _task_scores(metric_scores):
    """A task's score is the average of its metrics' scores, so a metric with
    many moments counts no more than one with few."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "Task": task,
                "Score": _mean(rows["Score"]),
                "Passed Every Run": _mean(rows["Passed Every Run"]),
                "Moments Reached": _mean(rows["Moments Reached"]),
                "Moments": int(rows["Moments"].sum()),
            }
            for task, rows in metric_scores.groupby("Task", sort=False)
        ],
        columns=[
            "Task",
            "Score",
            "Passed Every Run",
            "Moments Reached",
            "Moments",
        ],
    )
