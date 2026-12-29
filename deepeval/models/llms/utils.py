from typing import Any, Dict, Optional
import re
import json
import asyncio

from deepeval.errors import DeepEvalError


def trim_and_load_json(
    input_string: str,
) -> Dict:
    start = input_string.find("{")
    end = input_string.rfind("}") + 1
    if end == 0 and start != -1:
        input_string = input_string + "}"
        end = len(input_string)
    jsonStr = input_string[start:end] if start != -1 and end != 0 else ""

    try:
        return json.loads(jsonStr)
    except json.JSONDecodeError:
        # Some models emit a trailing comma before a closing ] or }. Strip it
        # and retry, but only after a direct parse fails, so valid JSON string
        # values containing ", ]" or ", }" are never corrupted.
        try:
            return json.loads(re.sub(r",\s*([\]}])", r"\1", jsonStr))
        except json.JSONDecodeError:
            error_str = "Evaluation LLM outputted an invalid JSON. Please use a better evaluation model."
            raise DeepEvalError(error_str)
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {str(e)}")


def requires_arbitrary_keys(
    json_schema: Any, defs: Optional[Dict] = None
) -> bool:
    """Whether a JSON schema can only be answered with an object that has
    arbitrary keys, such as the one a `Dict[str, str]` field produces.

    Structured outputs only return the keys a schema lists, so a provider that
    constrains decoding to such a schema can only return `{}` for that object.
    A union that also accepts another type is left alone: the model can still
    answer through it.
    """
    if not isinstance(json_schema, dict):
        return False
    if defs is None:
        defs = dict(json_schema.get("$defs", {}))
    if "$ref" in json_schema:
        # Popped so that a model that refers to itself is only followed once.
        target = defs.pop(json_schema["$ref"].rsplit("/", 1)[-1], None)
        return requires_arbitrary_keys(target, defs)
    options = json_schema.get("anyOf") or json_schema.get("oneOf")
    if options:
        options = [o for o in options if o.get("type") != "null"]
        return bool(options) and all(
            requires_arbitrary_keys(option, dict(defs)) for option in options
        )
    if json_schema.get("type") == "object":
        properties = json_schema.get("properties")
        if not properties:
            return bool(
                json_schema.get("additionalProperties")
                or json_schema.get("patternProperties")
            )
        return any(
            requires_arbitrary_keys(value, dict(defs))
            for value in properties.values()
        )
    if json_schema.get("type") == "array":
        return requires_arbitrary_keys(json_schema.get("items"), defs)
    return False


def safe_asyncio_run(coro):
    """
    Run an async coroutine safely.
    Falls back to run_until_complete if already in a running event loop.
    """
    try:
        return asyncio.run(coro)
    except RuntimeError:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                future = asyncio.ensure_future(coro)
                return loop.run_until_complete(future)
            else:
                return loop.run_until_complete(coro)
        except Exception:
            raise
    except Exception:
        raise
