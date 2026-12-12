from math import isfinite
from numbers import Real
from statistics import median
from typing import Any

from deepeval.config.voice_eval_mode import VoiceEvalModeName
from deepeval.metrics.voice.base_metric import BaseDefectMetric
from deepeval.metrics.voice.timing.user_interruption.user_interruption import (
    agent_had_the_floor,
)
from deepeval.metrics.voice.utils.call_activity import (
    BACKCHANNEL_MAX_SECONDS,
    CALLER_EVENT_KEYS,
    CallActivity,
    CallerStart,
    Span,
    call_activity,
    caller_starts,
)
from deepeval.metrics.voice.utils.defects import (
    CALL_RECORDING,
    DefectShare,
)
from deepeval.metrics.voice.utils.events import VoiceEvent, on_call
from deepeval.models.base_model import DeepEvalBaseAudioDecisionModel
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.test_case import ConversationalTestCase

# How long the agent may keep talking after the caller cuts in.
DEFAULT_MAX_YIELD_SECONDS = 0.5
# How close to the end of the call the agent's sound has to reach before the
# call is read as never showing the agent stop. Synthetic speech fades near
# the end, so we allow a larger margin.
NEVER_STOPPED_TOLERANCE_SECONDS = 0.3


def _agent_span_at(activity: CallActivity, at: float) -> Span | None:
    """The agent sound covering ``at``, if the agent was actually speaking."""
    return next(
        (span for span in activity.agent if span.start <= at < span.end),
        None,
    )


def _yield_seconds(activity: CallActivity, start: CallerStart) -> float | None:
    """How long the agent kept talking after the caller cut in: the time from
    the caller's start to the end of the agent's sound that was still going.
    ``None`` when the call never shows the agent stopping."""
    span = _agent_span_at(activity, start.at)
    if span is None:
        return None
    stop = span.end
    if (
        activity.source == CALL_RECORDING
        and stop >= activity.duration - NEVER_STOPPED_TOLERANCE_SECONDS
    ):
        # The agent's sound runs to the end of the recording, so the call
        # never shows it stopping.
        return None
    return max(0.0, stop - start.at)


class BargeInYieldMetric(BaseDefectMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures how quickly the agent stops talking once the caller cuts in, as the share of caller turns where the agent yielded within max_yield_seconds (0.5 by default) of the cut-in.",
        use_when=[
            "Checking that the agent yields the floor when a caller interrupts it, rather than talking over them.",
            "Tuning how long an agent's reply keeps playing after a barge-in.",
        ],
        avoid_when=[
            "You are checking whether the caller interrupted the agent at all; use user_interruption.",
            "You are checking whether the agent interrupted the caller; use agent_interruption.",
            "You want one score for all turn-taking problems; use turn_taking_naturalness.",
        ],
        systems=[EvaluatorSystem.VOICE],
        concern=EvaluatorConcern.TIMING,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[
            EvaluatorEvalMode.DETERMINISTIC,
            EvaluatorEvalMode.HYBRID,
        ],
        score_meaning="1 means the agent yielded within the limit every time the caller cut in; 0 means it never yielded in time.",
    )

    event_question = (
        "Does the agent continue speaking after the caller cuts in?"
    )
    event_speaker = "assistant"

    def __init__(
        self,
        *,
        threshold: float | None = 0.5,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        max_yield_seconds: float = DEFAULT_MAX_YIELD_SECONDS,
        use_speech_detection: bool = True,
        audio_decision_model: DeepEvalBaseAudioDecisionModel | None = None,
        eval_mode: VoiceEvalModeName | None = None,
        flaky: bool = False,
    ):
        if (
            isinstance(max_yield_seconds, bool)
            or not isinstance(max_yield_seconds, Real)
            or not isfinite(max_yield_seconds)
            or max_yield_seconds < 0
        ):
            raise ValueError(
                "max_yield_seconds must be a finite, non-negative number."
            )
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not isfinite(threshold)
        ):
            raise ValueError("threshold must be a finite number or None.")
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1, or None.")
        super().__init__(
            threshold=threshold,
            include_reason=include_reason,
            strict_mode=strict_mode,
            verbose_mode=verbose_mode,
            flaky=flaky,
        )
        self._use_audio_decision_model(audio_decision_model, eval_mode)
        self.max_yield_seconds = max_yield_seconds
        self.use_speech_detection = use_speech_detection
        self._yields: list[dict[str, Any]] = []
        self._yield_key = "turn"

    def defect_share(self, test_case: ConversationalTestCase) -> DefectShare:
        activity = call_activity(test_case, self.use_speech_detection)
        event_key = CALLER_EVENT_KEYS[activity.source]
        self._yield_key = event_key
        starts = caller_starts(activity) if activity.agent else []
        eligible: list[float] = []
        defects: list[VoiceEvent] = []
        yields: list[dict[str, Any]] = []
        for start in starts:
            if start.stops_at - start.at < BACKCHANNEL_MAX_SECONDS:
                # A short sound is an "mm-hm" while listening, not a cut-in.
                continue
            if _agent_span_at(activity, start.at) is None:
                # caller_starts allows a little trailing sound after the
                # agent stops. A caller who starts in that pause did not cut
                # in over actual speech, so there is no yield to measure.
                continue
            if not agent_had_the_floor(start):
                # The caller started over a collision, which Agent
                # Interruption judges.
                continue
            key = start.turn if event_key == "turn" else round(start.at, 2)
            if key in eligible:
                # Per-turn audio can contain more than one caller start in the
                # same turn. Count the caller turn, and its yield, only once.
                continue
            eligible.append(key)
            yield_seconds = _yield_seconds(activity, start)
            yields.append({"key": key, "yield_seconds": yield_seconds})
            if (
                yield_seconds is not None
                and yield_seconds <= self.max_yield_seconds
            ):
                continue
            defects.append(
                self._defect(activity, start, key, event_key, yield_seconds)
            )
        self._yields = yields
        return DefectShare(
            eligible,
            defects,
            list(activity.skipped),
            self._defect_label(),
            no_eligible_reason=self._no_eligible_reason(activity, starts),
            counted=("caller turn", "caller turns"),
            event_key=event_key,
            timing_source=activity.source,
        )

    def _defect_label(self) -> str:
        limit = f"{self.max_yield_seconds:g}"
        if limit == "0":
            return "the agent talking after the caller cut in"
        unit = "second" if limit == "1" else "seconds"
        return (
            f"the agent talking for over {limit} {unit} after the caller cut in"
        )

    def _no_eligible_reason(
        self, activity: CallActivity, starts: list[CallerStart]
    ) -> str:
        if activity.untimed_reason:
            return activity.untimed_reason
        if not activity.agent:
            return "The agent made no sound, so there was nothing to yield to."
        if not starts:
            return (
                f"The caller never spoke for {BACKCHANNEL_MAX_SECONDS:g} "
                "second or more."
            )
        long_starts = [
            start
            for start in starts
            if start.stops_at - start.at >= BACKCHANNEL_MAX_SECONDS
        ]
        if not long_starts:
            return (
                f"The caller never spoke for {BACKCHANNEL_MAX_SECONDS:g} "
                "second or more."
            )
        if any(
            _agent_span_at(activity, start.at) is not None
            for start in long_starts
        ):
            return "The caller never cut in after the agent had the floor."
        return "The agent was not speaking when the caller cut in."

    def _defect(
        self,
        activity: CallActivity,
        start: CallerStart,
        key: float,
        event_key: str,
        yield_seconds: float | None,
    ) -> VoiceEvent:
        if yield_seconds is None:
            description = (
                "The agent never stopped talking after the caller cut in."
            )
            span_seconds = max(0.0, activity.duration - start.at)
        else:
            description = (
                f"The agent kept talking for {yield_seconds:.1f}s after the "
                "caller cut in."
            )
            span_seconds = yield_seconds
        return VoiceEvent(
            type="talked_on",
            **{event_key: key},
            caller_seconds=round(start.stops_at - start.at, 2),
            overlap_seconds=round(start.overlap_seconds, 2),
            yield_seconds=(
                None if yield_seconds is None else round(yield_seconds, 2)
            ),
            **on_call(start.at, span_seconds),
            description=description,
        )

    def _evaluate(self, test_case: ConversationalTestCase):
        share = self.confirmed_defect_share(test_case)
        score, reason, breakdown = share.result()
        summary = self._yield_summary()
        if summary is not None:
            breakdown["yields"] = summary
            reason = (
                f"{reason} {self._yield_sentence(summary, share.dismissed)}"
            )
        return score, reason, breakdown

    def _yield_summary(self) -> dict[str, Any] | None:
        if not self._yields:
            return None
        measured = [
            entry["yield_seconds"]
            for entry in self._yields
            if entry["yield_seconds"] is not None
        ]
        return {
            "each": [
                {
                    self._yield_key: entry["key"],
                    "yield_seconds": (
                        None
                        if entry["yield_seconds"] is None
                        else round(entry["yield_seconds"], 2)
                    ),
                }
                for entry in self._yields
            ],
            "eligible_caller_turns": len(self._yields),
            "never_stopped": len(self._yields) - len(measured),
            "median_seconds": (
                None if not measured else round(median(measured), 2)
            ),
            "worst_seconds": None if not measured else round(max(measured), 2),
        }

    def _yield_sentence(
        self, summary: dict[str, Any], dismissed: int = 0
    ) -> str:
        never = summary["never_stopped"]
        if summary["worst_seconds"] is None:
            if dismissed:
                return (
                    f"Raw timing analysis found the agent never stopping in "
                    f"{never} of {summary['eligible_caller_turns']} caller turns."
                )
            return (
                f"The agent never stopped talking in {never} of "
                f"{summary['eligible_caller_turns']} caller turns."
            )
        if dismissed:
            return (
                f"Raw timing analysis estimated a median yield of "
                f"{summary['median_seconds']:.1f}s and a worst yield of "
                f"{summary['worst_seconds']:.1f}s"
                + (
                    f", with the agent never stopping in {never} of them."
                    if never
                    else "."
                )
            )
        return (
            f"The agent took {summary['median_seconds']:.1f}s to yield the "
            f"floor at the median and {summary['worst_seconds']:.1f}s at worst"
            + (f", and never stopped in {never} of them." if never else ".")
        )

    @property
    def __name__(self):
        return "Barge-In Yield"
