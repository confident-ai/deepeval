"""``trace_manager.configure(mask=...)`` covers what ``@observe`` holds raw: the
values async and generator functions take and return, and exceptions."""

import asyncio
import copy
import json
import re
import sys
from dataclasses import dataclass

import pytest

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.tracing import observe
from deepeval.tracing.context import current_trace_context
from deepeval.tracing.tracing import trace_manager

from .helpers import RecordingMetric

ct = pytest.importorskip("confident_trace")

QUESTION, ANSWER = "mail from jane@example.com", "mail to joe@example.com"
MASKED = ("mail from [EMAIL]", "mail to [EMAIL]")


@dataclass
class Message:
    text: str


def redact(data):
    if isinstance(data, str):
        return re.sub(r"\S+@\S+", "[EMAIL]", data)
    if isinstance(data, dict):
        return {key: redact(value) for key, value in data.items()}
    if isinstance(data, list):
        return [redact(value) for value in data]
    return data


@pytest.fixture(autouse=True)
def use_mask(monkeypatch):
    def use(mask):
        monkeypatch.setattr(trace_manager, "custom_mask_fn", mask)

    use(redact)
    return use


def call_sync(question, end):
    @observe()
    def call(question):
        return end()

    call(question)


def call_async(question, end):
    @observe()
    async def call(question):
        return end()

    asyncio.run(call(question))


def call_generator(question, end):
    @observe()
    def call(question):
        yield end()

    list(call(question))


def call_async_generator(question, end):
    @observe()
    async def call(question):
        yield end()

    async def drain():
        return [item async for item in call(question)]

    asyncio.run(drain())


def exported_span(exporter):
    ct.flush()
    (span,) = exporter.get_finished_spans()
    return span


def exported_content(exporter, key):
    """The input or output that the span and its trace export."""
    attributes = exported_span(exporter).attributes
    span, trace = (
        json.loads(attributes[f"confident.{scope}.{key}"])
        for scope in ("span", "trace")
    )
    assert span == trace
    return span


values = pytest.mark.parametrize(
    "value_of, exported_as",
    [
        (Message, lambda text: {"text": text}),
        (lambda text: (text, 0.5), lambda text: [text, 0.5]),
        (
            lambda text: {"history": [Message(text)]},
            lambda text: {"history": [{"text": text}]},
        ),
    ],
    ids=["object", "tuple", "nested"],
)


@values
@pytest.mark.parametrize("call", [call_async, call_generator])
def test_objects_and_tuples_are_masked(
    call, value_of, exported_as, exporter, ended
):
    call(value_of(QUESTION), lambda: value_of(ANSWER))

    masked = ({"question": exported_as(MASKED[0])}, exported_as(MASKED[1]))
    assert exported_content(exporter, "input") == masked[0]
    assert exported_content(exporter, "output") == masked[1]
    (span,) = ended[0].root_spans
    assert (span.input, span.output) == masked
    assert (ended[0].input, ended[0].output) == masked


@values
def test_async_generator_arguments_are_masked(value_of, exported_as, exporter):
    call_async_generator(value_of(QUESTION), lambda: None)

    assert exported_content(exporter, "input") == {
        "question": exported_as(MASKED[0])
    }


def test_circular_objects_are_masked(exporter):
    message = Message(QUESTION)
    message.reply_to = message
    call_async(message, lambda: None)

    assert exported_content(exporter, "input") == {
        "question": {"text": MASKED[0], "reply_to": "<circular>"}
    }


def test_a_mask_may_go_by_type(use_mask, exporter):
    """The mask gets the raw value first, not only its serialized form."""

    def by_type(data):
        if isinstance(data, dict):
            return {key: by_type(value) for key, value in data.items()}
        return "[MESSAGE]" if isinstance(data, Message) else data

    use_mask(by_type)
    call_async(Message("Jane Doe"), lambda: Message("Joe Bloggs"))

    assert exported_content(exporter, "input") == {"question": "[MESSAGE]"}
    assert exported_content(exporter, "output") == "[MESSAGE]"


def test_a_mask_may_replace_a_whole_value(use_mask, exporter):
    class Customer:
        def __init__(self, email):
            self.email = email

    @observe()
    async def call(question, customer):
        return customer

    use_mask(lambda data: "[PRIVATE]" if "@" in str(data) else data)
    asyncio.run(call("hi", Customer("jane@example.com")))

    assert exported_content(exporter, "input") == {
        "question": "hi",
        "customer": "[PRIVATE]",
    }
    assert exported_content(exporter, "output") == "[PRIVATE]"


def tag(data):
    """A mask that shows how often it was applied."""
    if isinstance(data, dict):
        return {key: tag(value) for key, value in data.items()}
    if isinstance(data, list):
        return [tag(value) for value in data]
    return f"<{data}>" if isinstance(data, str) else data


def tag_tuples(data):
    if isinstance(data, tuple):
        return tuple(tag_tuples(value) for value in data)
    if isinstance(data, dict):
        return {key: tag_tuples(value) for key, value in data.items()}
    return tag(data)


def tag_a_copy(data):
    return tag(copy.deepcopy(data))


def tag_messages(data):
    if isinstance(data, Message):
        return Message(tag(data.text))
    if isinstance(data, dict):
        return {key: tag_messages(value) for key, value in data.items()}
    return tag(data)


@pytest.mark.parametrize(
    "mask, value, masked",
    [
        (tag, "a", "<a>"),
        (tag, [Message("a"), "b"], [{"text": "<a>"}, "<b>"]),
        (
            tag,
            {"message": Message("a"), "note": "b"},
            {"message": {"text": "<a>"}, "note": "<b>"},
        ),
        (tag, [("a", 1), "b"], [["<a>", 1], "<b>"]),
        (tag_tuples, ("a", 1), ["<a>", 1]),
        (tag_tuples, (Message("a"), "b"), [{"text": "<a>"}, "<b>"]),
        (tag_messages, Message("a"), {"text": "<a>"}),
        (tag_a_copy, [Message("a"), "b"], [{"text": "<a>"}, "<b>"]),
    ],
    ids=[
        "plain",
        "list",
        "dict",
        "tuple in a list",
        "mask for tuples",
        "mask for tuples, object",
        "mask for objects",
        "mask that copies",
    ],
)
def test_each_value_is_masked_once(mask, value, masked, use_mask, exporter):
    use_mask(mask)
    call_async(value, lambda: value)

    assert exported_content(exporter, "input") == {"question": masked}
    assert exported_content(exporter, "output") == masked


@pytest.mark.parametrize(
    "restructure",
    [
        lambda messages: messages[1:],
        lambda messages: messages[::-1],
        lambda messages: {"messages": messages},
    ],
    ids=["drops one", "reorders", "wraps"],
)
def test_objects_that_the_mask_copies_and_moves_are_masked(
    restructure, use_mask, exporter
):
    def mask(data):
        if isinstance(data, list):
            data = restructure(copy.deepcopy(data))
        return redact(data)

    messages = [Message("hi"), Message(QUESTION), Message(ANSWER)]
    use_mask(mask)
    call_async("hi", lambda: messages)

    assert exported_content(exporter, "output") == restructure(
        [{"text": "hi"}, {"text": MASKED[0]}, {"text": MASKED[1]}]
    )


def test_a_mask_that_rejects_the_exported_form_does_not_fail_the_call(
    use_mask, exporter
):
    def reject_dicts(data):
        if isinstance(data, dict) and "text" in data:
            raise TypeError(data)
        return data

    use_mask(reject_dicts)
    call_async(Message(QUESTION), lambda: Message(ANSWER))

    assert exported_content(exporter, "input") == {"question": "<Message>"}
    assert exported_content(exporter, "output") == "<Message>"


@pytest.mark.parametrize("empty", ["", [], {}, 0, False])
def test_an_empty_masked_value_is_kept(empty, use_mask, exporter, ended):
    def clear(data):
        if isinstance(data, dict) and "question" in data:
            return {key: clear(value) for key, value in data.items()}
        return data if isinstance(data, Message) else empty

    use_mask(clear)
    call_async(Message(QUESTION), lambda: Message(ANSWER))

    assert exported_content(exporter, "input") == {"question": empty}
    assert exported_content(exporter, "output") == empty
    assert ended[0].root_spans[0].output == empty


def test_values_stay_raw_without_a_mask(use_mask, exporter, ended):
    use_mask(None)
    question, answer = Message(QUESTION), (ANSWER, 0.5)
    call_async(question, lambda: answer)

    (span,) = ended[0].root_spans
    assert span.input["question"] is question
    assert span.output is answer


def fail():
    raise ValueError(f"no answer for: {QUESTION}")


@pytest.mark.parametrize(
    "call", [call_sync, call_async, call_generator, call_async_generator]
)
def test_exception_text_is_masked(call, exporter, ended):
    with pytest.raises(ValueError, match=QUESTION):
        call(QUESTION, fail)

    masked = f"no answer for: {MASKED[0]}"
    assert exported_span(exporter).status.description == masked
    assert ended[0].root_spans[0].error == masked


@pytest.mark.parametrize(
    "mask",
    [
        lambda data: {**data} if data else data,
        lambda data: data if isinstance(data, dict) else None,
    ],
    ids=["raises", "returns None"],
)
def test_a_mask_that_rejects_text_keeps_the_exception(
    mask, use_mask, exporter, ended
):
    use_mask(mask)
    with pytest.raises(ValueError, match=QUESTION):
        call_async(QUESTION, fail)

    assert exported_span(exporter).status.description == "ValueError"
    assert ended[0].root_spans[0].error == "ValueError"


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_exception_text_is_masked_in_evaluations(run_async, exporter):
    traces = []

    @observe()
    def call():
        traces.append(current_trace_context.get())
        fail()

    @observe()
    async def a_call():
        traces.append(current_trace_context.get())
        fail()

    dataset = EvaluationDataset(goldens=[Golden(input="hi")])
    for _ in dataset.evals_iterator(
        metrics=[RecordingMetric()],
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
    ):
        if run_async:
            dataset.evaluate(a_call())
        else:
            with pytest.raises(ValueError):
                call()

    (span,) = traces[0].root_spans
    assert f"no answer for: {MASKED[0]}" in span.error


@pytest.mark.parametrize(
    "mask, question, answer",
    [
        (lambda data: "[PRIVATE]", "[PRIVATE]", "[PRIVATE]"),
        (lambda data: data, "<dict>", "<list>"),
    ],
    ids=["masked", "left as it is"],
)
def test_a_deeply_nested_value_does_not_fail_the_call(
    mask, question, answer, use_mask, exporter
):
    deep = [Message(QUESTION)]
    for _ in range(sys.getrecursionlimit()):
        deep = [deep]

    use_mask(mask)
    call_async(deep, lambda: deep)

    assert exported_content(exporter, "input") == question
    assert exported_content(exporter, "output") == answer


def test_a_value_that_another_thread_changes_does_not_fail_the_call(
    use_mask, exporter
):
    class Changing(dict):
        def items(self):
            raise RuntimeError("dictionary changed size during iteration")

    use_mask(lambda data: "[PRIVATE]")
    call_async("hi", lambda: Changing(message=Message(ANSWER)))

    assert exported_content(exporter, "output") == "[PRIVATE]"


def test_circular_containers_are_masked(use_mask, exporter):
    use_mask(lambda data: "[EMAIL]" if "@" in str(data) else data)
    history = [Message(QUESTION)]
    history.append(history)
    call_async({"history": history, "again": history}, lambda: None)

    assert exported_content(exporter, "input") == "[EMAIL]"


def test_a_circular_container_the_mask_leaves_does_not_fail_the_call(
    use_mask, exporter
):
    use_mask(lambda data: data)
    history = ["hi", (1, 2)]
    history.append(history)
    call_async(history, lambda: None)

    assert exported_content(exporter, "input") == {
        "question": ["hi", [1, 2], "<circular>"]
    }
