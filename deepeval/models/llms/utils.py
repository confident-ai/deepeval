from typing import Dict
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


def parsed_structured_output(completion):
    """Return the parsed result of a Structured Outputs chat completion.

    When the model refuses, OpenAI returns no parsed result and puts the
    explanation in `message.refusal`. Raise it here, so the caller sees the
    refusal instead of an invalid JSON error further down.
    """
    message = completion.choices[0].message
    if message.parsed is None and getattr(message, "refusal", None):
        raise DeepEvalError(
            f"Evaluation LLM refused to respond: {message.refusal}"
        )
    return message.parsed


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
