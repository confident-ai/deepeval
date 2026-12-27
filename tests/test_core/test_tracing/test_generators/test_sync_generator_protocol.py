"""@observe on a sync generator keeps the generator protocol: values passed
with send(), exceptions passed with throw() and the return value reach the
caller and the wrapped generator as they would without the decorator."""

from contextlib import contextmanager

import pytest

from deepeval.tracing import observe
from deepeval.tracing.context import current_span_context


@observe()
def running_total():
    total = 0
    while True:
        value = yield total
        if value is None:
            return total
        total += value


@observe()
def recovering_stream():
    try:
        yield "first"
        yield "second"
    except KeyError:
        yield "recovered"


@observe()
def answer_with_result():
    yield "thinking"
    return "final answer"


@contextmanager
@observe()
def suppressing_resource(events):
    try:
        yield "resource"
    except ValueError:
        events.append("handled")


class TestSyncGeneratorProtocol:

    def test_send_reaches_the_generator(self):
        gen = running_total()
        assert next(gen) == 0
        assert gen.send(5) == 5
        assert gen.send(10) == 15
        with pytest.raises(StopIteration) as stop:
            gen.send(None)
        assert stop.value.value == 15
        assert current_span_context.get() is None

    def test_throw_reaches_the_generator(self):
        gen = recovering_stream()
        assert next(gen) == "first"
        assert gen.throw(KeyError("retry")) == "recovered"
        assert list(gen) == []
        assert current_span_context.get() is None

    def test_unhandled_throw_still_propagates(self):
        gen = recovering_stream()
        next(gen)
        with pytest.raises(ValueError, match="boom"):
            gen.throw(ValueError("boom"))
        assert current_span_context.get() is None

    def test_yield_from_gets_the_return_value(self):
        def consumer():
            result = yield from answer_with_result()
            yield result

        assert list(consumer()) == ["thinking", "final answer"]
        assert current_span_context.get() is None

    def test_contextmanager_generator_sees_the_exception(self):
        events = []
        with suppressing_resource(events) as resource:
            assert resource == "resource"
            raise ValueError("inside the with block")

        assert events == ["handled"]
        assert current_span_context.get() is None
