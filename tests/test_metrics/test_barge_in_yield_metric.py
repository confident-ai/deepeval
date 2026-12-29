import pytest

import deepeval.metrics as core_metrics
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.evaluate.utils import create_metric_data
from deepeval.metrics.community import BargeInYieldMetric
from deepeval.metrics.community.barge_in_yield import barge_in_yield
from deepeval.metrics.voice.utils.call_activity import (
    CallActivity,
    CallerStart,
    Span,
)
from deepeval.metrics.voice.utils.defects import TURN_TIMESTAMPS
from deepeval.test_case import ConversationalTestCase, Turn
from tests.test_metrics.helpers import (
    CLEAN_GAPS,
    STAMPS_NOTE,
    measure,
    measure_recording,
    other_voice,
    speech_like,
    timed_call,
    timed_turn,
    to_audio,
    zeros,
)


def test_community_metric_is_not_exported_from_core_metrics():
    """New community metrics follow the staged contribution policy."""
    assert not hasattr(core_metrics, "BargeInYieldMetric")


@pytest.mark.asyncio
async def test_sync_async_and_metric_data_serialization_are_consistent():
    """The metric keeps the base voice metric's execution contracts."""
    turns = [
        timed_turn("assistant", 3.0, 0.0),
        timed_turn("user", 2.0, 2.0),
    ]
    test_case = ConversationalTestCase(turns=turns)

    metric = BargeInYieldMetric(
        max_yield_seconds=1.0, use_speech_detection=False
    )
    sync_score = metric.measure(test_case, _show_indicator=False)
    sync_reason = metric.reason
    sync_breakdown = metric.score_breakdown

    metric = BargeInYieldMetric(
        max_yield_seconds=1.0, use_speech_detection=False
    )
    async_score = await metric.a_measure(test_case, _show_indicator=False)

    assert async_score == sync_score
    assert metric.reason == sync_reason
    assert metric.score_breakdown == sync_breakdown

    data = create_metric_data(metric)
    assert data.name == "Barge-In Yield"
    assert data.score == sync_score
    assert data.reason == sync_reason
    assert data.success is True


@pytest.mark.parametrize("run_async", [False, True])
def test_evaluate_produces_normal_metric_data(run_async):
    """The community metric works in the standard evaluation pipeline."""
    test_case = ConversationalTestCase(
        turns=[
            timed_turn("assistant", 3.0, 0.0),
            timed_turn("user", 2.0, 2.0),
        ]
    )
    metric = BargeInYieldMetric(
        max_yield_seconds=1.0, use_speech_detection=False
    )

    result = evaluate(
        [test_case],
        [metric],
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(
            show_indicator=False,
            print_results=False,
            inspect_after_run=False,
        ),
        cache_config=CacheConfig(write_cache=False, use_cache=False),
    )

    assert len(result.test_results) == 1
    [metric_data] = result.test_results[0].metrics_data
    assert metric_data.name == "Barge-In Yield"
    assert metric_data.score == 1.0
    assert metric_data.success is True
    assert "yield the floor" in metric_data.reason.lower()


@pytest.mark.parametrize(
    "max_yield_seconds",
    [-0.1, float("nan"), float("inf"), True, False, "0.5", None],
)
def test_invalid_max_yield_seconds_is_rejected(max_yield_seconds):
    """A yield limit must describe a finite, non-negative duration."""
    with pytest.raises(
        ValueError,
        match="max_yield_seconds must be a finite, non-negative number",
    ):
        BargeInYieldMetric(max_yield_seconds=max_yield_seconds)


@pytest.mark.parametrize(
    "threshold", [float("nan"), float("inf"), -float("inf"), True, "0.5"]
)
def test_invalid_threshold_is_rejected(threshold):
    """A threshold must be a finite real number, or None for score-only mode."""
    with pytest.raises(
        ValueError, match="threshold must be a finite number or None"
    ):
        BargeInYieldMetric(threshold=threshold)


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_out_of_range_threshold_is_rejected(threshold):
    """The passing threshold must be comparable with a score from 0 to 1."""
    with pytest.raises(
        ValueError, match="threshold must be between 0 and 1, or None"
    ):
        BargeInYieldMetric(threshold=threshold)


def test_none_threshold_supports_score_only_mode():
    """None remains the documented score-only threshold."""
    metric = BargeInYieldMetric(threshold=None)
    assert metric.threshold is None


def test_a_caller_cut_in_after_greeting_agent_yields_promptly(tmp_path):
    """Agent greets, caller cuts in, agent stops within threshold → score 1."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=0.5, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(2.15))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 1.0
    assert metric.score_breakdown["eligible_turns"] == 1
    assert metric.score_breakdown["timing_source"] == "call_recording"
    yields = metric.score_breakdown["yields"]
    assert yields["eligible_caller_turns"] == 1
    # When score is 1.0 (all yields under threshold), there are no defect events
    assert metric.score_breakdown["events"] == []


def test_a_caller_cut_in_agent_yields_just_under_threshold(tmp_path):
    """Agent keeps talking ~0.95s after cut-in, still under 1s default → score 1."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=1.0, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(2.95))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 1.0
    yields = metric.score_breakdown["yields"]
    assert yields["eligible_caller_turns"] == 1
    # When score is 1.0, there are no defect events
    assert metric.score_breakdown["events"] == []


def test_a_yield_exactly_at_the_threshold_passes(tmp_path, monkeypatch):
    """The configured limit is inclusive."""
    monkeypatch.setattr(
        barge_in_yield, "_yield_seconds", lambda activity, start: 0.5
    )
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=0.5, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 1.0
    assert metric.score_breakdown["events"] == []
    assert metric.score_breakdown["yields"]["each"] == [
        {"caller_start": 2.0, "yield_seconds": 0.5}
    ]


def test_a_caller_cut_in_agent_talks_over_threshold(tmp_path):
    """Agent keeps talking 1.5s after cut-in, over default 0.5s → defect."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=0.5, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 0.0
    [event] = metric.score_breakdown["events"]
    assert event["type"] == "talked_on"
    assert event["yield_seconds"] > 1.0


def test_later_reply_does_not_extend_the_interrupted_speech():
    """A later agent reply is not counted as time spent yielding."""
    activity = CallActivity(
        source=TURN_TIMESTAMPS,
        agent=(Span(0.0, 2.2), Span(3.0, 4.0)),
        caller=(Span(2.0, 3.0),),
        duration=4.0,
    )
    start = CallerStart(2.0, 3.0, 1, True, 2.0, 1.0)

    assert barge_in_yield._yield_seconds(activity, start) == pytest.approx(0.2)


def test_caller_starting_after_the_agent_stopped_is_not_eligible():
    """Trailing sound does not make a caller in a pause a barge-in."""
    activity = CallActivity(
        source=TURN_TIMESTAMPS,
        agent=(Span(0.0, 2.2), Span(2.8, 4.0)),
        caller=(Span(2.25, 3.5),),
        duration=4.0,
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        barge_in_yield, "call_activity", lambda test_case, detection: activity
    )
    try:
        metric = BargeInYieldMetric(
            max_yield_seconds=2.0, use_speech_detection=False
        )
        score, reason, breakdown = metric._evaluate(
            ConversationalTestCase(turns=[Turn(role="user", content="Hello.")])
        )
    finally:
        monkeypatch.undo()

    assert score is None
    assert breakdown["eligible_turns"] == 0
    assert "agent was not speaking" in reason.lower()


def test_agent_stopping_near_the_end_is_treated_as_never_stopping(tmp_path):
    """A fade within 0.3 s of the recording end doesn't show a real stop."""
    from deepeval.test_case import ConversationalTestCase
    from tests.test_metrics.helpers import recording, stereo_recording

    path = stereo_recording(
        tmp_path / "call.wav",
        agent=[(0.0, speech_like(4.8))],
        caller=[(2.0, other_voice(3.0))],
        seconds=5.0,
    )
    turns = timed_call(CLEAN_GAPS)
    tc = ConversationalTestCase(turns=turns, audio=recording(path))
    metric = BargeInYieldMetric(
        max_yield_seconds=0.5, use_speech_detection=False
    )
    metric.measure(tc, _show_indicator=False)

    assert metric.score == 0.0
    [event] = metric.score_breakdown["events"]
    assert "yield_seconds" not in event
    assert event["duration_seconds"] == 3.0
    assert "never stopped" in event["description"].lower()


def test_agent_never_stops_after_caller_cuts_in(tmp_path):
    """Agent's sound runs to end of recording → never stopped = defect."""
    from deepeval.test_case import ConversationalTestCase
    from tests.test_metrics.helpers import recording, stereo_recording

    path = stereo_recording(
        tmp_path / "call.wav",
        agent=[(0.0, speech_like(6.0))],
        caller=[(2.0, other_voice(3.0))],
        seconds=5.0,
    )
    turns = timed_call(CLEAN_GAPS)
    tc = ConversationalTestCase(turns=turns, audio=recording(path))
    metric = BargeInYieldMetric(
        max_yield_seconds=0.5, use_speech_detection=False
    )
    metric.measure(tc, _show_indicator=False)
    assert metric.score == 0.0
    [event] = metric.score_breakdown["events"]
    assert event["type"] == "talked_on"
    assert "yield_seconds" not in event  # None values excluded
    assert "never stopped" in event["description"].lower()


def test_a_short_mm_hm_is_not_a_cut_in(tmp_path):
    """Caller says 'mm-hm' (< 1s) while agent talks → not eligible (skipped)."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=0.5, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(4.0))],
        caller=[(1.5, speech_like(0.6)), (5.0, other_voice(2.0))],
    )
    assert metric.score is None
    assert metric.score_breakdown["eligible_turns"] == 0
    assert "agent was not speaking" in metric.reason.lower()


def test_turn_timestamps_mode_works(tmp_path):
    """Same logic with turn timestamps (no recording)."""
    turns = [
        timed_turn("assistant", 3.0, 0.0),  # agent starts at 0
        timed_turn("user", 2.0, 2.0),  # caller cuts in at 2.0
        timed_turn("assistant", 1.0, 4.0, seed=1),  # agent stops at 5.0
    ]
    metric = measure(
        BargeInYieldMetric(max_yield_seconds=1.0, use_speech_detection=False),
        turns,
    )
    assert metric.score == 1.0
    assert STAMPS_NOTE in metric.reason
    # When score is 1.0 (yield within threshold), there are no defect events
    assert metric.score_breakdown["events"] == []
    yields = metric.score_breakdown["yields"]
    assert yields["eligible_caller_turns"] == 1


def test_caller_waits_for_agent_no_cut_in(tmp_path):
    """Caller starts after agent stops → no eligible turns (skipped)."""
    metric = measure_recording(
        BargeInYieldMetric(use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(2.0))],
        caller=[(3.0, other_voice(2.0))],
    )
    assert metric.score is None
    assert "agent was not speaking" in metric.reason.lower()
    assert metric.score_breakdown["eligible_turns"] == 0


def test_agent_not_speaking_when_caller_cuts_in(tmp_path):
    """Agent was silent, caller speaks → not a barge-in (skipped)."""
    metric = measure_recording(
        BargeInYieldMetric(use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(1.0))],
        caller=[(2.5, other_voice(2.0))],
    )
    assert metric.score is None
    assert "agent was not speaking" in metric.reason.lower()
    assert metric.score_breakdown["eligible_turns"] == 0


def test_one_caller_turn_with_two_starts_is_counted_once():
    """A pause inside one caller turn doesn't count that turn twice."""
    line = speech_like(1.5) + zeros(1.5) + speech_like(1.5, seed=1)
    turns = [
        timed_turn("assistant", 8.0, 0.0),
        Turn(
            role="user",
            content="Two thoughts.",
            audio=to_audio(line, start_time=1.5),
        ),
    ]
    metric = measure(
        BargeInYieldMetric(max_yield_seconds=0.5, use_speech_detection=False),
        turns,
    )
    assert metric.score_breakdown["eligible_turns"] == 1
    assert metric.score_breakdown["turns_with_events"] == 1
    assert len(metric.score_breakdown["events"]) == 1
    assert metric.score_breakdown["yields"]["eligible_caller_turns"] == 1
    assert len(metric.score_breakdown["yields"]["each"]) == 1


def test_duplicate_starts_keep_score_counts_and_summary_consistent(
    monkeypatch,
):
    """The score, eligible count, and yield summary all count one turn."""
    activity = CallActivity(
        source=TURN_TIMESTAMPS,
        agent=(Span(0.0, 5.0, turn=0),),
        caller=(Span(1.5, 3.0, turn=1), Span(4.0, 5.5, turn=1)),
        duration=6.0,
    )
    starts = [
        CallerStart(1.5, 3.0, 1, True, 1.5, 1.5),
        CallerStart(4.0, 5.5, 1, True, 4.0, 1.5),
    ]
    monkeypatch.setattr(
        barge_in_yield, "call_activity", lambda test_case, detection: activity
    )
    monkeypatch.setattr(barge_in_yield, "caller_starts", lambda current: starts)

    metric = BargeInYieldMetric(
        max_yield_seconds=0.5, use_speech_detection=False
    )
    score, _, breakdown = metric._evaluate(
        ConversationalTestCase(turns=[Turn(role="user", content="Hello.")])
    )

    assert score == 0.0
    assert breakdown["eligible_turns"] == 1
    assert breakdown["turns_with_events"] == 1
    assert len(breakdown["events"]) == 1
    assert breakdown["yields"]["eligible_caller_turns"] == 1
    assert len(breakdown["yields"]["each"]) == 1


def test_reason_contains_median_and_worst(tmp_path):
    """Reason string describes how long the agent took to yield."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=0.5, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(3.5)), (8.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0)), (10.0, other_voice(3.0))],
    )
    reason = metric.reason
    assert "to yield the floor" in reason.lower()
    assert "median" in reason.lower()
    assert "worst" in reason.lower()


def test_no_agent_sound_reason_uses_yield_terminology():
    """A skipped result explains this metric's behavior, not interruption."""
    metric = measure(
        BargeInYieldMetric(use_speech_detection=False),
        [timed_turn("user", 2.0, 0.0)],
    )
    assert metric.score is None
    assert "nothing to yield to" in metric.reason.lower()
    assert "interrupt" not in metric.reason.lower()


def test_short_caller_sound_during_agent_speech_explains_missing_floor():
    """A brief sound while the agent talks is not mistaken for a long turn."""
    metric = measure(
        BargeInYieldMetric(use_speech_detection=False),
        [
            timed_turn("assistant", 3.0, 0.0),
            timed_turn("user", 0.5, 2.0),
        ],
    )
    assert metric.score is None
    assert metric.score_breakdown["eligible_turns"] == 0
    assert "never spoke for 1 second or more" in metric.reason.lower()


def test_custom_threshold(tmp_path):
    """Custom max_yield_seconds changes the verdict."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=2.0, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 1.0
    assert "over 2 seconds" in metric.reason


def test_zero_limit_has_readable_reason(tmp_path):
    """A zero-second limit does not produce the awkward 'over 0 seconds'."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=0.0, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 0.0
    assert "talking after the caller cut in" in metric.reason
    assert "over 0 seconds" not in metric.reason


def test_one_second_limit_uses_singular_reason(tmp_path):
    """The reason does not say 'over 1 seconds'."""
    metric = measure_recording(
        BargeInYieldMetric(max_yield_seconds=1.0, use_speech_detection=False),
        tmp_path,
        agent=[(0.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert "over 1 second " in metric.reason
    assert "over 1 seconds" not in metric.reason


def test_a_call_missing_a_start_time_is_skipped(tmp_path):
    """Without timestamps, the metric explains why it cannot time the call."""
    turns = [
        timed_turn("assistant", 3.0, 0.0),
        timed_turn("user", 2.0, 2.0),
    ]
    turns[0].audio.start_time = None
    metric = measure(
        BargeInYieldMetric(max_yield_seconds=1.0, use_speech_detection=False),
        turns,
    )
    assert metric.score is None
    assert "start_time" in metric.reason


def test_hybrid_mode_with_audio_decision_model(tmp_path):
    """Hybrid mode runs and can dismiss events."""
    from tests.test_metrics.system_one_fakes import FakeAudioDecisionModel

    model = FakeAudioDecisionModel(probability=0.2)
    metric = measure_recording(
        BargeInYieldMetric(
            max_yield_seconds=0.5,
            use_speech_detection=False,
            eval_mode="hybrid",
            audio_decision_model=model,
        ),
        tmp_path,
        agent=[(0.0, speech_like(3.5))],
        caller=[(2.0, other_voice(3.0))],
    )
    assert metric.score == 1.0
    assert metric.score_breakdown["dismissed_events"] == 1
    assert "raw timing analysis" in metric.reason.lower()
    assert len(model.clips) == 1
    assert model.questions == [
        "Does the agent continue speaking after the caller cuts in?"
    ]
