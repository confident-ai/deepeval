"""``trace_manager.configure(mask=...)`` covers the content user code sets."""

import json
import re

import pytest
from openai.types.chat import ChatCompletionMessage

from deepeval.test_case import LLMTestCase
from deepeval.tracing import (
    next_agent_span,
    next_llm_span,
    next_retriever_span,
    next_span,
    next_tool_span,
    observe,
    trace,
    update_current_span,
    update_current_trace,
)
from deepeval.tracing.patchers import patch_openai_client
from deepeval.tracing.tracing import trace_manager

ct = pytest.importorskip("confident_trace")

QUESTION, ANSWER = "mail from jane@example.com", "mail to joe@example.com"
MASKED = ("mail from [EMAIL]", "mail to [EMAIL]")


def redact(data):
    if isinstance(data, str):
        return re.sub(r"\S+@\S+", "[EMAIL]", data)
    if isinstance(data, dict):
        return {key: redact(value) for key, value in data.items()}
    if isinstance(data, list):
        return [redact(value) for value in data]
    return data


@pytest.fixture(autouse=True)
def mask(monkeypatch):
    monkeypatch.setattr(trace_manager, "custom_mask_fn", redact)


@pytest.fixture(params=["fields", "test_case"])
def content(request):
    """The two ways to give an input and output."""
    if request.param == "fields":
        return {"input": QUESTION, "output": ANSWER}
    return {"test_case": LLMTestCase(input=QUESTION, actual_output=ANSWER)}


def exported_content(exporter, scope):
    ct.flush()
    (span,) = exporter.get_finished_spans()
    return tuple(
        json.loads(span.attributes[f"confident.{scope}.{key}"])
        for key in ("input", "output")
    )


def test_span_updates_are_masked(content, exporter, ended):
    @observe()
    def call():
        update_current_span(**content)

    call()

    assert exported_content(exporter, "span") == MASKED
    (span,) = ended[0].root_spans
    assert (span.input, span.output) == MASKED


def test_trace_updates_are_masked(content, exporter, ended):
    @observe()
    def call():
        update_current_trace(**content)

    call()

    assert exported_content(exporter, "trace") == MASKED
    assert (ended[0].input, ended[0].output) == MASKED


def test_updates_inside_a_confident_trace_span_are_masked(content, exporter):
    with ct.span("generate", type="llm"):
        update_current_span(**content)

    assert exported_content(exporter, "span") == MASKED


def test_the_trace_context_manager_is_masked(exporter, ended):
    with trace(input=QUESTION, output=ANSWER):
        with ct.span("generate", type="llm"):
            pass

    assert exported_content(exporter, "trace") == MASKED
    assert (ended[0].input, ended[0].output) == MASKED


@pytest.mark.parametrize(
    "stage, span_type",
    [
        (next_span, "llm"),
        (next_agent_span, "agent"),
        (next_llm_span, "llm"),
        (next_tool_span, "tool"),
        (next_retriever_span, "retriever"),
    ],
)
def test_staged_span_fields_are_masked(
    stage, span_type, content, exporter, ended
):
    with trace():
        with stage(**content):
            with ct.span("call", type=span_type):
                pass

    (span,) = ended[0].root_spans
    assert (span.input, span.output) == MASKED


def test_a_patched_client_is_masked(openai_client, exporter, ended):
    client = openai_client("text")
    patch_openai_client(client)
    messages = [{"role": "user", "content": QUESTION}]

    @observe(type="llm")
    def call():
        client.chat.completions.create(model="gpt-4o-mini", messages=messages)

    call()

    masked = [{"role": "user", "content": MASKED[0]}]
    assert exported_content(exporter, "span") == (masked, "sunny")
    (span,) = ended[0].root_spans
    assert span.input == masked


def test_the_mask_sees_what_objects_contain(exporter, ended):
    # Agent loops append the reply itself to their messages.
    reply = ChatCompletionMessage(role="assistant", content=ANSWER)

    @observe()
    def call():
        update_current_span(input=[reply], output=reply)

    call()

    (message,), output = exported_content(exporter, "span")
    assert (message["content"], output["content"]) == (MASKED[1], MASKED[1])


def test_each_value_is_masked_once_and_only_when_set(
    monkeypatch, exporter, ended
):
    monkeypatch.setattr(
        trace_manager, "custom_mask_fn", lambda data: f"<{data}>"
    )

    @observe()
    def call():
        update_current_span(output="a")
        update_current_span(input="q")

    call()

    assert exported_content(exporter, "span") == ("<q>", "<a>")
    (span,) = ended[0].root_spans
    assert (span.input, span.output) == ("<q>", "<a>")


@pytest.mark.parametrize(
    "update, scope",
    [(update_current_span, "span"), (update_current_trace, "trace")],
)
def test_a_value_masked_to_nothing_is_kept(
    update, scope, monkeypatch, exporter, ended
):
    # Not replaced by the arguments and result that ``@observe`` captures.
    monkeypatch.setattr(
        trace_manager,
        "custom_mask_fn",
        lambda data: "" if isinstance(data, str) else data,
    )

    @observe()
    def call(prompt):
        update(input=QUESTION, output=ANSWER)
        return {"text": prompt}

    call("hello")

    assert exported_content(exporter, scope) == ("", "")
    kept = ended[0].root_spans[0] if scope == "span" else ended[0]
    assert (kept.input, kept.output) == ("", "")


def test_the_trace_context_manager_masks_each_value_once(monkeypatch):
    calls = []
    monkeypatch.setattr(trace_manager, "custom_mask_fn", calls.append)

    with trace(input="q", output="a"):
        pass

    assert calls == ["q", "a"]


def test_masking_leaves_the_callers_test_case_alone(exporter):
    test_case = LLMTestCase(input=QUESTION, actual_output=ANSWER)

    @observe()
    def call():
        update_current_span(test_case=test_case)

    call()

    assert (test_case.input, test_case.actual_output) == (QUESTION, ANSWER)
