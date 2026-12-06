from bencheval.models.base_model import (
    BenchEvalBaseModel,
    BenchEvalBaseLLM,
    BenchEvalBaseEmbeddingModel,
    BenchEvalBaseTTS,
    BenchEvalBaseSTT,
    BenchEvalBaseSystemOneModel,
    BenchEvalBaseAudioDecisionModel,
)
from bencheval.models.llms import (
    OpenAIModel,
    AzureOpenAIModel,
    LocalModel,
    OllamaModel,
    AnthropicModel,
    GeminiModel,
    AmazonBedrockModel,
    LiteLLMModel,
    KimiModel,
    GrokModel,
    DeepSeekModel,
    PortkeyModel,
    OpenRouterModel,
)
from bencheval.models.gateway import GatewayModel
from bencheval.models.embedding_models import (
    OpenAIEmbeddingModel,
    AzureOpenAIEmbeddingModel,
    LocalEmbeddingModel,
    OllamaEmbeddingModel,
)
from bencheval.models.tts import (
    CartesiaTTSModel,
    DeepgramTTSModel,
    ElevenLabsTTSModel,
    OpenAITTSModel,
)
from bencheval.models.stt import (
    AssemblyAISTTModel,
    CartesiaSTTModel,
    DeepgramSTTModel,
    ElevenLabsSTTModel,
    OpenAISTTModel,
)
from bencheval.models.system_one import (
    HumeDecisionModel,
    OpenAIAudioDecisionModel,
    OpenAIDecisionModel,
    TypeSafeModel,
)

__all__ = [
    "BenchEvalBaseModel",
    "BenchEvalBaseLLM",
    "BenchEvalBaseEmbeddingModel",
    "BenchEvalBaseTTS",
    "BenchEvalBaseSTT",
    "BenchEvalBaseSystemOneModel",
    "BenchEvalBaseAudioDecisionModel",
    "TypeSafeModel",
    "OpenAIDecisionModel",
    "HumeDecisionModel",
    "OpenAIAudioDecisionModel",
    "OpenAIModel",
    "AzureOpenAIModel",
    "LocalModel",
    "OllamaModel",
    "AnthropicModel",
    "GeminiModel",
    "AmazonBedrockModel",
    "LiteLLMModel",
    "GatewayModel",
    "KimiModel",
    "GrokModel",
    "DeepSeekModel",
    "OpenAIEmbeddingModel",
    "AzureOpenAIEmbeddingModel",
    "LocalEmbeddingModel",
    "OllamaEmbeddingModel",
    "PortkeyModel",
    "OpenRouterModel",
    "OpenAITTSModel",
    "OpenAISTTModel",
    "CartesiaTTSModel",
    "DeepgramTTSModel",
    "ElevenLabsTTSModel",
    "AssemblyAISTTModel",
    "CartesiaSTTModel",
    "DeepgramSTTModel",
    "ElevenLabsSTTModel",
]


def __getattr__(name: str):
    if name == "GPTModel":
        from bencheval.models.llms.openai_model import warn_gpt_model_deprecated

        warn_gpt_model_deprecated()
        return OpenAIModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
