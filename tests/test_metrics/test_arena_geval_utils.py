import json

from bencheval.metrics.arena_g_eval.utils import format_arena_test_case
from bencheval.test_case import (
    ArenaTestCase,
    Contestant,
    LLMTestCase,
    SingleTurnParams,
)
from bencheval.test_case.llm_test_case import RetrievedContextData


def _arena_test_case(retrieval_context):
    return ArenaTestCase(
        contestants=[
            Contestant(
                name="v1",
                test_case=LLMTestCase(
                    input="What is the capital of France?",
                    actual_output="Paris.",
                    retrieval_context=retrieval_context,
                ),
            ),
            Contestant(
                name="v2",
                test_case=LLMTestCase(
                    input="What is the capital of France?",
                    actual_output="It is Paris.",
                    retrieval_context=retrieval_context,
                ),
            ),
        ]
    )


def _formatted_retrieval_contexts(retrieval_context):
    formatted, _ = format_arena_test_case(
        [
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        _arena_test_case(retrieval_context),
    )
    parsed = json.loads(repr(formatted))
    contexts = []
    for contestant in parsed["arena_test_cases"].values():
        inner = json.loads(contestant)
        contexts.append(inner["retrieval_context"])
    return contexts


def test_retrieval_context_with_retrieved_context_data():
    contexts = _formatted_retrieval_contexts(
        [
            RetrievedContextData(
                context="Paris is the capital of France.", source="wiki"
            )
        ]
    )
    assert contexts == [
        ["wiki: Paris is the capital of France."],
        ["wiki: Paris is the capital of France."],
    ]


def test_retrieval_context_with_plain_strings_unchanged():
    contexts = _formatted_retrieval_contexts(
        ["Paris is the capital of France.", "France is in Europe."]
    )
    assert contexts == [
        ["Paris is the capital of France.", "France is in Europe."],
        ["Paris is the capital of France.", "France is in Europe."],
    ]


def test_arena_prompt_keeps_non_ascii_text_readable():
    korean_input = "여권 재발급하려면 어떤 서류가 필요한가요?"
    korean_output = "신분증과 사진이 필요합니다."
    test_case = ArenaTestCase(
        contestants=[
            Contestant(
                name="a",
                test_case=LLMTestCase(
                    input=korean_input, actual_output=korean_output
                ),
            ),
            Contestant(
                name="b",
                test_case=LLMTestCase(
                    input=korean_input, actual_output="신청서만 있으면 됩니다."
                ),
            ),
        ]
    )
    formatted, _ = format_arena_test_case(
        [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT], test_case
    )

    prompt_section = repr(formatted)

    assert korean_input in prompt_section
    assert korean_output in prompt_section
    assert "\\u" not in prompt_section
