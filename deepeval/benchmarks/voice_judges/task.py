from enum import Enum


class VoiceJudgesTask(Enum):
    TIMING = "timing"
    RESPONSIVENESS = "responsiveness"
    AUDIO_DEFECTS = "audio_defects"
    AUDIO_LEVEL = "audio_level"
    PROSODY = "prosody"
    MIXED = "mixed"
