from operator import index
from typing import Any, Optional

from deepeval.models import DeepEvalBaseLLM


def unwrap_model_response(response: Any) -> Any:
    """Native models return (response, cost); custom models may omit cost."""
    return response[0] if isinstance(response, tuple) else response


def should_use_batch(model: DeepEvalBaseLLM, batch_size: Optional[int] = None):
    if batch_size is None:
        return False

    if isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer or None.")
    try:
        size = index(batch_size)
    except TypeError as exc:
        raise TypeError("batch_size must be an integer or None.") from exc
    if size < 0:
        raise ValueError("batch_size must be greater than or equal to 0.")
    if size == 0:
        return False

    if not hasattr(model, "batch_generate"):
        return False

    return True
