from deepeval.models.base_model import DeepEvalModelData
from deepeval.models.llms.constants import ModelDataRegistry

DEFAULT_TYPESAFE_MODEL = "jev-latest"

# Jev is priced on input tokens only; output tokens are free.
_JEV_INPUT_PRICE = 0.042 / 1e6

# Jev 1.13 context budget (https://docs.typesafe.ai/models): the whole request
# (state plus every question) must fit in 64k tokens, and the state plus the
# single longest question must fit in 32k. Every current Jev alias points at
# 1.13, so one pair of limits covers the registry.
JEV_MAX_REQUEST_TOKENS = 64_000
JEV_MAX_STATE_TOKENS = 32_000


def _jev() -> DeepEvalModelData:
    return DeepEvalModelData(input_price=_JEV_INPUT_PRICE, output_price=0.0)


TYPESAFE_MODELS_DATA = ModelDataRegistry(
    {
        "jev-1.13.0": _jev,
        "jev-latest": _jev,
        "jev-preview": _jev,
    }
)

DEFAULT_OPENAI_DECISION_MODEL = "gpt-6-luna"

# OpenAI Decisions bills uncached input tokens only; output tokens are free.
_GPT_6_LUNA_INPUT_PRICE = 0.10 / 1e6

OPENAI_DECISIONS_MAX_QUESTIONS = 400


def _gpt_6_luna() -> DeepEvalModelData:
    return DeepEvalModelData(
        input_price=_GPT_6_LUNA_INPUT_PRICE, output_price=0.0
    )


OPENAI_DECISION_MODELS_DATA = ModelDataRegistry(
    {
        "gpt-6-luna": _gpt_6_luna,
    }
)

DEFAULT_HUME_DECISION_MODEL = "audio-decisions"

# Hume bills input tokens only.
_HUME_AUDIO_DECISIONS_INPUT_PRICE = 0.47 / 1e6

HUME_MAX_QUESTIONS = 20
HUME_MAX_CHOICES = 20


def _hume_audio_decisions() -> DeepEvalModelData:
    return DeepEvalModelData(
        input_price=_HUME_AUDIO_DECISIONS_INPUT_PRICE, output_price=0.0
    )


HUME_DECISION_MODELS_DATA = ModelDataRegistry(
    {
        "audio-decisions": _hume_audio_decisions,
    }
)

DEFAULT_OPENAI_AUDIO_DECISION_MODEL = "gpt-audio"

# Nace serves Drex through the same Decisions API shape as OpenAI.
NACE_BASE_URL = "https://console.nace.ai/v1"
DEFAULT_NACE_MODEL = "drex-max-v1.2"
# Nace bills input tokens only. Any other Drex name (`drex-latest`, retired
# ids) is served, and billed, by drex-max-v1.2.
DREX_INPUT_PRICES = {
    "drex-max-v1.2": 0.04 / 1e6,
    "drex-max-finance": 0.03 / 1e6,
}
