from array import array

import pytest

from deepeval.metrics import BackgroundNoiseMetric, PausesMetric
from deepeval.metrics.voice.utils.analysis import analyze_audio
from tests.test_metrics.system_one_fakes import FakeAudioDecisionModel
from tests.test_metrics.helpers import (
    agent_speech,
    clip_shape,
    measure,
    to_audio,
    with_noise,
    with_pause,
    with_reply_audio,
    zeros,
)


def test_noise_louder_than_the_silence_cutoff_still_lowers_the_snr():
    snrs = [
        analyze_audio(
            to_audio(with_noise(agent_speech(), level))
        ).estimated_snr_db
        for level in (-50, -40, -30, -25)
    ]
    assert snrs == sorted(snrs, reverse=True)
    assert snrs[-1] < 10


def test_background_noise_limit_is_configurable():
    turns = with_reply_audio(1, with_noise(agent_speech(), -30))
    assert measure(BackgroundNoiseMetric(min_snr_db=10), turns).score == 1.0


def test_a_negative_snr_limit_is_rejected():
    with pytest.raises(ValueError):
        BackgroundNoiseMetric(min_snr_db=-1)


def test_a_reply_too_short_to_measure_noise_is_skipped():
    metric = measure(
        BackgroundNoiseMetric(),
        with_reply_audio(1, with_noise(agent_speech(1.5), -30)),
    )
    assert metric.score == 1.0
    assert metric.score_breakdown["eligible_turns"] == 2
    assert [entry["turn"] for entry in metric.score_breakdown["skipped"]] == [1]


def test_short_clips_keep_the_earlier_snr_estimate():
    clip = with_noise(agent_speech(1.5), -30)
    # Without pauses quieter than the silence cutoff, the earlier estimate
    # assumes 40 dB; the composite metrics keep scoring short clips that way.
    assert analyze_audio(to_audio(clip)).estimated_snr_db == pytest.approx(40.0)


def test_noise_the_decision_model_does_not_hear_is_dismissed():
    model = FakeAudioDecisionModel(probability=0.1)
    turns = with_reply_audio(1, with_noise(agent_speech(), -30))
    metric = measure(
        BackgroundNoiseMetric(eval_mode="hybrid", audio_decision_model=model),
        turns,
    )
    assert metric.score == 1.0
    assert metric.score_breakdown["dismissed_events"] == 1
    # The whole reply it was measured on.
    [clip] = model.clips
    assert clip_shape(clip)[1] == pytest.approx(3.0, abs=0.05)


def test_clean_speech_with_digital_zero_pauses_is_not_flagged_as_noisy():
    gated = array("h", [0 if abs(s) < 300 else s for s in agent_speech()])
    assert analyze_audio(to_audio(gated)).estimated_snr_db >= 40.0
    metric = measure(BackgroundNoiseMetric(), with_reply_audio(1, gated))
    assert metric.score == 1.0


def test_edge_zero_padding_does_not_mask_background_noise():
    noisy = with_noise(agent_speech(), -30)
    padded = zeros(0.5) + noisy + zeros(0.5)
    assert analyze_audio(to_audio(padded)).estimated_snr_db < 18.0
    metric = measure(BackgroundNoiseMetric(), with_reply_audio(1, padded))
    assert metric.score < 1.0


def test_digital_zero_long_pause_keeps_pauses_detection_and_high_snr():
    gated = array("h", [0 if abs(s) < 300 else s for s in agent_speech()])
    with_long_zero_pause = with_pause(gated, 1.0, 5.0, noise=0)
    assert (
        analyze_audio(to_audio(with_long_zero_pause)).estimated_snr_db >= 40.0
    )
    assert (
        measure(
            BackgroundNoiseMetric(), with_reply_audio(1, with_long_zero_pause)
        ).score
        == 1.0
    )
    [event] = measure(
        PausesMetric(), with_reply_audio(1, with_long_zero_pause)
    ).score_breakdown["events"]
    assert event["type"] == "long_pause"
