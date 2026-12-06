from .instrumentator import (
    ConfidentInstrumentationSettings,
    BenchEvalInstrumentationSettings,
)
from .otel import instrument_pydantic_ai

__all__ = [
    "BenchEvalInstrumentationSettings",
    # Deprecated alias kept for backward compatibility — emits a
    # ``DeprecationWarning`` on instantiation. Prefer
    # ``BenchEvalInstrumentationSettings`` in new code.
    "ConfidentInstrumentationSettings",
]
