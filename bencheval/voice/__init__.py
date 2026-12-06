from bencheval.voice.protocol import VoiceProtocol
from bencheval.voice.config import VoiceConfig
from bencheval.voice.interruption import InterruptionSchedule
from bencheval.voice.floor_control import FloorController, FloorState
from bencheval.voice.turn_detection import TurnDetection
from bencheval.voice.connectors import (
    BaseVoiceConnector,
    ConnectorTurn,
    AgentEvent,
    CallbackVoiceConnector,
    LiveKitConnector,
    LiveKitProvider,
    PhoneConnector,
    SIPConnector,
    SipMediaEncryption,
    SipTransport,
    BaseWebSocketConnector,
    ElevenLabsConnector,
    WebSocketConnector,
    WebRTCConnector,
    SilenceTimeoutMixin,
    PipecatConnector,
    TwilioProvider,
    VapiConnector,
)

__all__ = [
    "VoiceProtocol",
    "VoiceConfig",
    "InterruptionSettings",
    "InterruptionSchedule",
    "FloorController",
    "FloorState",
    "TurnDetection",
    "BaseVoiceConnector",
    "ConnectorTurn",
    "AgentEvent",
    "CallbackVoiceConnector",
    "LiveKitConnector",
    "LiveKitProvider",
    "PhoneConnector",
    "SIPConnector",
    "SipMediaEncryption",
    "SipTransport",
    "BaseWebSocketConnector",
    "ElevenLabsConnector",
    "WebSocketConnector",
    "WebRTCConnector",
    "SilenceTimeoutMixin",
    "PipecatConnector",
    "TwilioProvider",
    "VapiConnector",
]

# Resolved lazily: these live with `Persona` in `bencheval.dataset`, which
# imports `bencheval.models`, which imports this package.
_PERSONA_TYPES = {
    "InterruptionBehavior": "InterruptionBehavior",
    "InterruptionSettings": "InterruptionBehavior",
    "OverlapBehavior": "OverlapBehavior",
}


def __getattr__(name: str):
    if name in _PERSONA_TYPES:
        from bencheval.dataset import golden

        return getattr(golden, _PERSONA_TYPES[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
