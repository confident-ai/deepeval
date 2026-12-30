import json

import pytest

from deepeval.metrics import (
    ResponseDelayConsistencyMetric,
    ResponseLatencyMetric,
)
from deepeval.test_case import Audio, ConversationalTestCase, Turn


def _timed_case(latency_ms):
    # The audio contents need not decode to use explicit timestamps and
    # duration: the normal timing path falls back to the complete interval.
    # This isolates recorded latency without generating or fetching audio.
    turns = []
    cursor = 0.0
    for gap in (0.5, 6.0, 0.5):
        for role, at in (("user", cursor), ("assistant", cursor + 2.0 + gap)):
            turns.append(
                Turn(
                    role=role,
                    content="A reply" if role == "assistant" else "A question",
                    audio=Audio(
                        dataBase64="AA==",
                        mimeType="audio/wav",
                        duration=2.0,
                        start_time=at,
                    ),
                )
            )
        cursor = turns[-1].audio.start_time + 2.5
    turns[3].latency_ms = latency_ms
    return ConversationalTestCase(turns=turns)


@pytest.mark.parametrize(
    "metric_class", [ResponseLatencyMetric, ResponseDelayConsistencyMetric]
)
@pytest.mark.parametrize(
    "latency_ms", [float("nan"), float("inf"), -float("inf")]
)
def test_nonfinite_recorded_latency_uses_timed_audio(metric_class, latency_ms):
    expected = metric_class(use_speech_detection=False)
    expected.measure(_timed_case(None), _show_indicator=False)
    assert expected.score == pytest.approx(2 / 3)

    actual = metric_class(use_speech_detection=False)
    actual.measure(_timed_case(latency_ms), _show_indicator=False)

    assert actual.score == pytest.approx(expected.score)
    assert actual.score_breakdown == expected.score_breakdown
    json.dumps(actual.score_breakdown, allow_nan=False)


@pytest.mark.parametrize(("latency_ms", "score"), [(0.0, 1.0), (5000.0, 2 / 3)])
def test_finite_recorded_latency_still_overrides_timed_audio(latency_ms, score):
    metric = ResponseLatencyMetric(use_speech_detection=False)
    metric.measure(_timed_case(latency_ms), _show_indicator=False)
    assert metric.score == pytest.approx(score)
    assert metric.score_breakdown["eligible_turns"] == 3


def test_negative_finite_recorded_latency_remains_an_overlap():
    metric = ResponseLatencyMetric(use_speech_detection=False)
    metric.measure(_timed_case(-2000.0), _show_indicator=False)
    assert metric.score == 1.0
    assert metric.score_breakdown["eligible_turns"] == 2
    assert metric.score_breakdown["skipped"] == [
        {"turn": 3, "error": "Agent started before the caller finished."}
    ]


def test_nonfinite_latency_does_not_invent_missing_timestamps():
    case = _timed_case(float("nan"))
    case.turns[2].audio.start_time = None
    metric = ResponseLatencyMetric(use_speech_detection=False)
    metric.measure(case, _show_indicator=False)
    assert metric.score is None
    assert "start_time" in metric.reason


def test_nonfinite_latency_still_skips_contiguous_audio_without_measurable_gap():
    expected_case = _timed_case(None)
    actual_case = _timed_case(float("nan"))
    for case in (expected_case, actual_case):
        caller = case.turns[2].audio
        case.turns[3].audio.start_time = caller.start_time + caller.duration
    expected = ResponseLatencyMetric(use_speech_detection=False)
    expected.measure(expected_case, _show_indicator=False)
    assert expected.score_breakdown["eligible_turns"] == 2

    actual = ResponseLatencyMetric(use_speech_detection=False)
    actual.measure(actual_case, _show_indicator=False)
    assert actual.score_breakdown == expected.score_breakdown
