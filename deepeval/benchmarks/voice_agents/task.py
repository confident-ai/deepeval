from enum import Enum


class VoiceAgentsTask(Enum):
    TIMING = "timing"
    RESPONSIVENESS = "responsiveness"
    SPEECH_QUALITY = "speech_quality"
    AUDIO_DEFECTS = "audio_defects"
    AUDIO_LEVEL = "audio_level"
    PROSODY = "prosody"
