import pytest

from deepeval.config.settings import get_settings, reset_settings
from deepeval.key_handler import KEY_FILE_HANDLER, SpeechKeyValues
from deepeval.models.speech_selection import (
    describe_stt_selection,
    describe_tts_selection,
)


PROVIDERS = [
    ("TTS", "ELEVENLABS", "ElevenLabsTTSModel"),
    ("TTS", "CARTESIA", "CartesiaTTSModel"),
    ("TTS", "DEEPGRAM", "DeepgramTTSModel"),
    ("STT", "ELEVENLABS", "ElevenLabsSTTModel"),
    ("STT", "CARTESIA", "CartesiaSTTModel"),
    ("STT", "DEEPGRAM", "DeepgramSTTModel"),
    ("STT", "ASSEMBLYAI", "AssemblyAISTTModel"),
]


def selection(family):
    return (
        describe_tts_selection()
        if family == "TTS"
        else describe_stt_selection()
    )


@pytest.mark.parametrize("family,provider,model_class", PROVIDERS)
@pytest.mark.parametrize("configured", [None, False, True])
def test_effective_speech_flag_takes_precedence_over_legacy_store(
    monkeypatch, hidden_store_dir, family, provider, model_class, configured
):
    monkeypatch.setenv("DEEPEVAL_DISABLE_LEGACY_KEYFILE", "1")
    flag = f"USE_{provider}_{family}"
    KEY_FILE_HANDLER.write_key(SpeechKeyValues[flag], "YES")
    if configured is not None:
        monkeypatch.setenv(flag, "1" if configured else "0")
    reset_settings(reload_dotenv=False)
    assert getattr(get_settings(), flag) is configured

    expected_class = (
        f"OpenAI{family}Model" if configured is False else model_class
    )
    assert selection(family) == (expected_class, None)


@pytest.mark.parametrize("family", ["TTS", "STT"])
def test_false_openai_flag_allows_another_legacy_provider(
    monkeypatch, hidden_store_dir, family
):
    monkeypatch.setenv("DEEPEVAL_DISABLE_LEGACY_KEYFILE", "1")
    flag = f"USE_OPENAI_{family}"
    KEY_FILE_HANDLER.write_key(SpeechKeyValues[flag], "YES")
    KEY_FILE_HANDLER.write_key(SpeechKeyValues[f"USE_DEEPGRAM_{family}"], "YES")
    monkeypatch.setenv(flag, "0")
    reset_settings(reload_dotenv=False)

    assert selection(family) == (f"Deepgram{family}Model", None)


@pytest.mark.parametrize("family", ["TTS", "STT"])
def test_effective_false_speech_setting_beats_legacy_store(
    monkeypatch, hidden_store_dir, family
):
    monkeypatch.setenv("DEEPEVAL_DISABLE_LEGACY_KEYFILE", "1")
    flag = f"USE_DEEPGRAM_{family}"
    KEY_FILE_HANDLER.write_key(SpeechKeyValues[flag], "YES")
    reset_settings(reload_dotenv=False)
    setattr(get_settings(), flag, False)

    assert selection(family) == (f"OpenAI{family}Model", None)


@pytest.mark.enable_dotenv
@pytest.mark.parametrize("family", ["TTS", "STT"])
def test_false_speech_flag_from_dotenv_beats_legacy_store(
    monkeypatch, hidden_store_dir, env_path, family
):
    flag = f"USE_DEEPGRAM_{family}"
    KEY_FILE_HANDLER.write_key(SpeechKeyValues[flag], "YES")
    env_path.write_text(f"{flag}=0\n", encoding="utf-8")
    monkeypatch.delenv(flag, raising=False)
    reset_settings(reload_dotenv=True)
    assert getattr(get_settings(), flag) is False

    assert selection(family) == (f"OpenAI{family}Model", None)
