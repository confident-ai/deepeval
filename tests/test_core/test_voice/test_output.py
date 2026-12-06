from array import array

import pytest

from bencheval.test_case import Audio, ConversationalTestCase, Turn
from bencheval.voice.connectors import audio_utils
from bencheval.voice.output import _concat_wav_turns, save_conversation_audio


def test_concat_wav_turns_normalizes_formats_and_skips_missing_audio():
    mono_8khz = audio_utils.pcm16_to_wav_bytes(
        b"\x01\x00" * 80, sample_rate=8000, num_channels=1
    )
    stereo_16khz = audio_utils.pcm16_to_wav_bytes(
        b"\x01\x00" * 320, sample_rate=16000, num_channels=2
    )
    turns = [
        Turn(
            role="user",
            content="Hello",
            audio=Audio.from_bytes(mono_8khz, "audio/wav"),
        ),
        Turn(role="assistant", content="Missing audio is allowed"),
        Turn(
            role="user",
            content="Again",
            audio=Audio.from_bytes(stereo_16khz, "audio/wav"),
        ),
    ]

    combined = _concat_wav_turns(turns)

    assert combined is not None
    pcm, rate, channels = audio_utils.wav_bytes_to_pcm16(combined)
    assert rate == 8000
    assert channels == 1
    assert len(pcm) == 320


@pytest.mark.parametrize(
    ("target_rate", "source_rate", "expected"),
    [
        (8000, 16000, [0, 2000]),
        (16000, 8000, [0, 500, 1000, 1500, 2000, 2500, 3000, 3000]),
    ],
)
def test_save_conversation_audio_resamples_at_target_sample_times(
    tmp_path, target_rate, source_rate, expected
):
    first_wav = audio_utils.pcm16_to_wav_bytes(b"\x00\x00", target_rate)
    source_pcm = array("h", [0, 1000, 2000, 3000]).tobytes()
    second_wav = audio_utils.pcm16_to_wav_bytes(source_pcm, source_rate)
    test_case = ConversationalTestCase(
        turns=[
            Turn(
                role="user",
                content="Hello",
                audio=Audio.from_bytes(first_wav, "audio/wav", start_time=0),
            ),
            Turn(
                role="assistant",
                content="Hi",
                audio=Audio.from_bytes(
                    second_wav, "audio/wav", start_time=1 / target_rate
                ),
            ),
        ]
    )

    save_conversation_audio(
        test_case, output_dir=str(tmp_path), run_label="test"
    )

    combined = (tmp_path / "test" / "bencheval-conversation.wav").read_bytes()
    pcm, rate, channels = audio_utils.wav_bytes_to_pcm16(combined)
    assert (rate, channels) == (target_rate, 1)
    assert array("h", pcm).tolist() == [0, *expected]


def test_render_starts_at_the_first_clip_but_keeps_gaps_between_clips():
    """Setup time before the first word is trimmed; real gaps are kept."""
    clip = audio_utils.pcm16_to_wav_bytes(
        b"\x01\x00" * 8000, sample_rate=8000, num_channels=1
    )

    def timed_audio(start_time: float) -> Audio:
        return Audio.from_bytes(
            clip, "audio/wav", sampleRate=8000, start_time=start_time
        )

    turns = [
        Turn(role="user", content="Hi", audio=timed_audio(11.5)),
        Turn(role="assistant", content="Hello", audio=timed_audio(14.5)),
    ]

    combined = _concat_wav_turns(turns)

    assert combined is not None
    pcm, rate, _ = audio_utils.wav_bytes_to_pcm16(combined)
    # 11.5s of lead-in is gone: first clip (1s) + 2s gap + second clip (1s).
    assert len(pcm) / 2 / rate == 4.0
