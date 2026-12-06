from typing import Any, Optional

from bencheval.models import BenchEvalBaseLLM


def unwrap_model_response(response: Any) -> Any:
    """Native models return (response, cost); custom models may omit cost."""
    return response[0] if isinstance(response, tuple) else response


def should_use_batch(model: BenchEvalBaseLLM, batch_size: Optional[int] = None):
    if batch_size is None:
        return False

    if not hasattr(model, "batch_generate"):
        return False

    return True
