import warnings
from typing import Optional

from bencheval.cli.utils import WWW, with_utm
from bencheval.integrations.pydantic_ai.instrumentator import instrument


def instrument_pydantic_ai(
    # Deprecated, ignored: a Confident AI platform setting. Don't build on it.
    api_key: Optional[str] = None,
):
    docs_url = with_utm(
        f"{WWW}/docs/integrations/third-party/pydantic-ai",
        medium="python_sdk",
        content="pydantic_ai_otel_deprecation",
    )
    warnings.warn(
        "instrument_pydantic_ai is deprecated and will be removed in a future version. "
        f"Please use the new BenchEvalInstrumentationSettings instead. Docs: {docs_url}",
        DeprecationWarning,
        stacklevel=2,
    )
    instrument()
