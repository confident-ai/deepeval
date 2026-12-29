import asyncio
import inspect
import json
import re
import shutil
import tempfile
from contextlib import contextmanager

from typing import Dict, List, Optional, Any, Iterator, TextIO, Union

from deepeval.dataset.api import Golden
from deepeval.dataset.golden import ConversationalGolden, Persona
from deepeval.test_case import (
    LLMTestCase,
    ConversationalTestCase,
    MCPPromptCall,
    MCPResourceCall,
    MCPToolCall,
    Turn,
    RetrievedContextData,
)

# Single source of truth for how list-valued cells are flattened into a single
# csv/jsonl cell. Every save path joins on these and every load path splits on
# them, so a save/load round-trip is lossless.
DELIMITER = "|"
TOOLS_DELIMITER = ";"


_LOCAL_ONLY_EXPECTATION_FIELDS = ("model", "eval_mode")
# Expected labels feed local classifier evaluation; goldens on the platform
# have nowhere to store them, and the API rejects the whole golden if sent.
_LOCAL_ONLY_GOLDEN_FIELDS = ("expectedLabels",)


@contextmanager
def _open_export_file(
    file_path: str, newline: Optional[str] = None
) -> Iterator[TextIO]:
    """Serialize completely before opening the destination for replacement.

    A disk-backed temporary stream avoids buffering a whole export in memory.
    Serialization failures leave the destination untouched; copying failures
    are still ordinary file I/O errors.
    """
    with tempfile.TemporaryFile(
        mode="w+", encoding="utf-8", newline=newline
    ) as buffer:
        yield buffer
        buffer.seek(0)
        with open(
            file_path, "w", encoding="utf-8", newline=newline
        ) as destination:
            shutil.copyfileobj(buffer, destination)


def strip_local_golden_fields(golden_bodies: List[Dict[str, Any]]):
    for golden_body in golden_bodies:
        for field in _LOCAL_ONLY_GOLDEN_FIELDS:
            golden_body.pop(field, None)
        expectations = golden_body.get("expectations")
        if not expectations:
            continue
        for field in _LOCAL_ONLY_EXPECTATION_FIELDS:
            expectations.pop(field, None)


def serialize_golden_for_api(
    golden: Union[Golden, ConversationalGolden], finalized: bool
) -> Dict[str, Any]:
    golden._prepare_for_api()
    golden_body = golden.model_dump(by_alias=True, exclude_none=True)
    strip_local_golden_fields([golden_body])
    golden_body["finalized"] = finalized
    return golden_body


# RetrievedContextData declares an @model_serializer, so a plain model_dump
# flattens it and a save/load round-trip loses the source. Serialize each item
# to a namespaced, parseable marker instead, and reconstruct it on load.
_RETRIEVED_CONTEXT_MARKER = re.compile(
    r"^deepeval_source=(?P<source>.*?),deepeval_context=(?P<context>.*)$"
)


def persona_kwargs(raw_persona: Any, user_description: Optional[str]) -> Dict:
    """Build the `ConversationalGolden` persona kwarg from one loaded row.

    Files written before personas existed only carry `user_description`, which
    the golden upgrades (with a deprecation warning) on construction.
    """
    if isinstance(raw_persona, Persona):
        return {"persona": raw_persona}
    if isinstance(raw_persona, dict):
        return {"persona": Persona(**raw_persona)}
    return {"user_description": user_description}


def serialize_persona(persona: Optional[Persona]) -> Optional[Dict]:
    """Dump a persona for file output, omitting defaults to keep rows small."""
    if persona is None:
        return None
    return persona.model_dump(exclude_defaults=True, mode="json")


def serialize_retrieval_context(retrieval_context):
    """Serialize retrieval_context items for file output, preserving the
    source/context of any RetrievedContextData via a reconstructable marker."""
    if retrieval_context is None:
        return None
    return [
        (
            f"deepeval_source={item.source},deepeval_context={item.context}"
            if isinstance(item, RetrievedContextData)
            else item
        )
        for item in retrieval_context
    ]


def join_retrieval_context(retrieval_context, delimiter=DELIMITER):
    """Flat join of serialized retrieval_context for csv/jsonl cells."""
    serialized = serialize_retrieval_context(retrieval_context)
    if serialized is None:
        return None
    return delimiter.join(str(item) for item in serialized)


def join_context(context, delimiter=DELIMITER):
    """Flat join of context for csv/jsonl cells."""
    if context is None:
        return None
    return delimiter.join(str(item) for item in context)


def reconstruct_retrieval_context(retrieval_context):
    """Inverse of serialize_retrieval_context: rebuild RetrievedContextData
    from any marker strings, leaving plain strings untouched."""
    if retrieval_context is None:
        return None
    reconstructed = []
    for item in retrieval_context:
        if isinstance(item, str):
            match = _RETRIEVED_CONTEXT_MARKER.match(item)
            if match:
                reconstructed.append(
                    RetrievedContextData(
                        source=match.group("source"),
                        context=match.group("context"),
                    )
                )
                continue
        reconstructed.append(item)
    return reconstructed


def convert_test_cases_to_goldens(
    test_cases: List[LLMTestCase],
) -> List[Golden]:
    goldens = []
    for test_case in test_cases:
        golden = {
            "input": test_case.input,
            "actual_output": test_case.actual_output,
            "expected_output": test_case.expected_output,
            "context": test_case.context,
            # Pass retrieval_context through unchanged so save_as serializes
            # any RetrievedContextData via the shared marker (and reloads it),
            # rather than flattening to .context and dropping the source here.
            "retrieval_context": test_case.retrieval_context,
            "tools_called": test_case.tools_called,
            "expected_tools": test_case.expected_tools,
            "token_cost": test_case.token_cost,
            "input_token_count": test_case.input_token_count,
            "output_token_count": test_case.output_token_count,
            "additional_metadata": test_case.metadata,
            "expectations": test_case.expectations,
        }
        goldens.append(Golden(**golden))
    return goldens


def convert_goldens_to_test_cases(
    goldens: List[Golden],
    _alias: Optional[str] = None,
    _id: Optional[str] = None,
    _version: Optional[str] = None,
) -> List[LLMTestCase]:
    test_cases = []
    for index, golden in enumerate(goldens):
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=golden.actual_output,
            expected_output=golden.expected_output,
            context=golden.context,
            retrieval_context=golden.retrieval_context,
            tools_called=golden.tools_called,
            expected_tools=golden.expected_tools,
            token_cost=golden.token_cost,
            input_token_count=golden.input_token_count,
            output_token_count=golden.output_token_count,
            name=golden.name,
            comments=golden.comments,
            metadata=golden.additional_metadata,
            expected_labels=golden.expected_labels,
            expectations=golden.expectations,
        )
        test_case._dataset_alias = _alias
        test_case._dataset_id = _id
        test_case._dataset_version = _version
        test_case._dataset_rank = index
        test_cases.append(test_case)
    return test_cases


def convert_convo_test_cases_to_convo_goldens(
    test_cases: List[ConversationalTestCase],
) -> List[ConversationalGolden]:
    goldens = []
    for test_case in test_cases:
        if not test_case.scenario:
            raise ValueError(
                "Please provide a scenario in your 'ConversationalTestCase' to convert it to a 'ConversationalGolden'."
            )
        golden = {
            "scenario": test_case.scenario,
            "turns": test_case.turns,
            "expected_outcome": test_case.expected_outcome,
            "expected_tools": test_case.expected_tools,
            # A test case only keeps the flattened text, so rebuild a minimal
            # persona rather than tripping the `user_description` deprecation.
            "persona": (
                Persona(characteristics=test_case.user_description)
                if test_case.user_description
                else None
            ),
            "context": test_case.context,
            "additional_metadata": test_case.metadata,
            "expectations": test_case.expectations,
        }
        goldens.append(ConversationalGolden(**golden))
    return goldens


def convert_convo_goldens_to_convo_test_cases(
    goldens: List[ConversationalGolden],
    _alias: Optional[str] = None,
    _id: Optional[str] = None,
    _version: Optional[str] = None,
) -> List[ConversationalTestCase]:
    test_cases = []
    for index, golden in enumerate(goldens):
        test_case = ConversationalTestCase(
            turns=golden.turns or [],
            scenario=golden.scenario,
            expected_outcome=golden.expected_outcome,
            expected_tools=golden.expected_tools,
            user_description=golden.user_description,
            context=golden.context,
            name=golden.name,
            metadata=golden.additional_metadata,
            comments=golden.comments,
            expected_labels=golden.expected_labels,
            expectations=golden.expectations,
        )
        test_case._dataset_alias = _alias
        test_case._dataset_id = _id
        test_case._dataset_version = _version
        test_case._dataset_rank = index
        test_cases.append(test_case)
    return test_cases


def trimAndLoadJson(input_string: str) -> Any:
    stripped = input_string.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        # Strip a trailing comma before a closing ] or } and retry, but only
        # after a direct parse fails, so valid JSON string values containing
        # ", ]" or ", }" are never corrupted.
        try:
            return json.loads(re.sub(r",\s*([\]}])", r"\1", stripped))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {input_string}. Error: {str(e)}")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {str(e)}")


def format_turns(turns: List[Turn]) -> str:
    res = []
    for turn in turns:
        # Safely convert nested Pydantic models (ToolCall/MCP calls) to dicts
        def _dump_list(models):
            if not models:
                return None
            dumped = []
            for m in models:
                if hasattr(m, "model_dump"):
                    dumped.append(
                        m.model_dump(
                            mode="json", by_alias=True, exclude_none=True
                        )
                    )
                elif hasattr(m, "dict"):
                    dumped.append(m.dict(exclude_none=True))
                else:
                    dumped.append(m)
            return dumped if len(dumped) > 0 else None

        cur_turn = {
            "role": turn.role,
            "content": turn.content,
            "user_id": turn.user_id if turn.user_id is not None else None,
            "retrieval_context": serialize_retrieval_context(
                turn.retrieval_context
            ),
            "tools_called": _dump_list(turn.tools_called),
            "mcp_tools_called": _dump_list(turn.mcp_tools_called),
            "mcp_resources_called": _dump_list(turn.mcp_resources_called),
            "mcp_prompts_called": _dump_list(turn.mcp_prompts_called),
            "metadata": turn.metadata if turn.metadata else None,
        }
        res.append(cur_turn)
    try:
        return json.dumps(res, ensure_ascii=False)
    except Exception as e:
        raise ValueError(f"Error serializing turns: {e}")


def _restore_mcp_calls(turn: Dict[str, Any]) -> None:
    if not any(
        turn.get(field)
        for field in (
            "mcp_tools_called",
            "mcp_resources_called",
            "mcp_prompts_called",
        )
    ):
        return

    # The MCP SDK is optional for datasets without recorded calls.
    from mcp.types import CallToolResult, GetPromptResult, ReadResourceResult

    for field, call_type, result_type in (
        ("mcp_tools_called", MCPToolCall, CallToolResult),
        ("mcp_resources_called", MCPResourceCall, ReadResourceResult),
        ("mcp_prompts_called", MCPPromptCall, GetPromptResult),
    ):
        calls = turn.get(field)
        if not isinstance(calls, list):
            continue
        restored = []
        for call in calls:
            if isinstance(call, dict):
                result = result_type.model_validate(call.get("result"))
                call = call_type.model_validate({**call, "result": result})
            restored.append(call)
        turn[field] = restored


def parse_turns(turns_str: Any) -> List[Turn]:
    # Accept either a JSON string or a Python list
    if isinstance(turns_str, str):
        try:
            parsed = json.loads(turns_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}")
    elif isinstance(turns_str, list):
        parsed = turns_str
    else:
        raise TypeError("Expected a JSON string or a list of turns.")

    if not isinstance(parsed, list):
        raise TypeError("Expected a list of turns.")

    res = []
    for i, turn in enumerate(parsed):
        if not isinstance(turn, dict):
            raise TypeError(f"Turn at index {i} is not a dictionary.")

        # Ensuring 'role' and 'content' are strings
        if "role" not in turn or not isinstance(turn["role"], str):
            raise ValueError(f"Turn at index {i} is missing a valid 'role'.")
        if "content" not in turn or not isinstance(turn["content"], str):
            raise ValueError(f"Turn at index {i} is missing a valid 'content'.")

        turn = turn.copy()
        if "retrieval_context" in turn:
            turn["retrieval_context"] = reconstruct_retrieval_context(
                turn["retrieval_context"]
            )
        _restore_mcp_calls(turn)

        try:
            # Pydantic v2
            res.append(Turn.model_validate(turn))
        except AttributeError:
            # Pydantic v1 fallback
            res.append(Turn.parse_obj(turn))

    return res


def coerce_to_task(obj: Any) -> asyncio.Future[Any]:
    # already a Task so just return it
    if isinstance(obj, asyncio.Task):
        return obj

    # If it is a future, it is already scheduled, so just return it
    if asyncio.isfuture(obj):
        # type: ignore[return-value]  # it is an awaitable, gather accepts it
        return obj

    # bare coroutine must be explicitly scheduled using create_task to bind to loop & track
    if asyncio.iscoroutine(obj):
        return asyncio.create_task(obj)

    # generic awaitable (any object with __await__) will need to be wrapped so create_task accepts it
    if inspect.isawaitable(obj):

        async def _wrap(awaitable):
            return await awaitable

        return asyncio.create_task(_wrap(obj))

    # not awaitable, so time to sound the alarm!
    raise TypeError(
        f"Expected Task/Future/coroutine/awaitable, got {type(obj).__name__}"
    )
