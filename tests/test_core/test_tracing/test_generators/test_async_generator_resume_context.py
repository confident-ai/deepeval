import asyncio
from builtins import anext
import json
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from deepeval.tracing.otel.setup import (
    ensure_confident_trace,
    shutdown_confident_trace,
)
from opentelemetry import trace as otel
from deepeval.tracing import observe
from deepeval.tracing.context import (
    current_trace_context,
    current_span_context,
    update_current_trace,
)
from deepeval.tracing.tracing import trace_manager


class TraceCapture:
    def __init__(self):
        self.provider = TracerProvider(
            sampler=ALWAYS_ON, shutdown_on_exit=False
        )
        self.exporter = InMemorySpanExporter()

    def spans(self):
        self.provider.force_flush()
        return {span.name: span for span in self.exporter.get_finished_spans()}


@pytest.fixture
def local_trace_runtime(monkeypatch):
    shutdown_confident_trace()
    capture = TraceCapture()
    assert ensure_confident_trace(
        exporter=capture.exporter, tracer_provider=capture.provider
    )
    monkeypatch.setattr(trace_manager, "sampling_rate", 1.0)
    try:
        yield capture
    finally:
        shutdown_confident_trace()
        capture.provider.shutdown()


def ids():
    s = otel.get_current_span().get_span_context()
    t = current_trace_context.get()
    p = current_span_context.get()
    return (
        s.trace_id,
        s.span_id,
        getattr(t, "uuid", None),
        getattr(p, "uuid", None),
    )


@pytest.mark.asyncio
async def test_cross_task_root(local_trace_runtime, monkeypatch):
    monkeypatch.setattr(trace_manager, "tracing_enabled", True)
    records = {}
    closed = {}
    orig = trace_manager.end_trace

    def end(t):
        if t in trace_manager.active_traces:
            closed[t] = trace_manager.active_traces[t]
        orig(t)

    monkeypatch.setattr(trace_manager, "end_trace", end)

    @observe(name="A-child")
    def child():
        records["child"] = ids()

    @observe(name="A-generator")
    async def gen():
        records["A"] = ids()
        yield "first"
        update_current_trace(metadata={"owner": "A"})
        child()
        yield "second"

    @observe(name="B")
    async def b(g):
        before = ids()
        assert await anext(g) == "second"
        assert ids() == before
        with pytest.raises(StopAsyncIteration):
            await anext(g)
        assert ids() == before

    g = gen()
    assert await asyncio.create_task(anext(g)) == "first"
    assert ids() == (0, 0, None, None)
    await asyncio.create_task(b(g))
    assert not trace_manager.active_traces
    spans = local_trace_runtime.spans()
    assert (
        spans["A-child"].parent.span_id == spans["A-generator"].context.span_id
    )
    assert json.loads(
        spans["A-generator"].attributes["confident.trace.metadata"]
    ) == {"owner": "A"}
    assert "confident.trace.metadata" not in spans["B"].attributes
    assert closed[records["A"][2]].metadata == {"owner": "A"}
    assert all(
        t.metadata != {"owner": "A"}
        for id_, t in closed.items()
        if id_ != records["A"][2]
    )


@pytest.mark.asyncio
async def test_parent_first_close(local_trace_runtime):
    @observe()
    async def child():
        yield 1
        yield 2

    @observe()
    async def parent():
        g = child()
        assert await anext(g) == 1
        return g

    g = await parent()
    assert len(trace_manager.active_traces) == 1
    assert ids() == (0, 0, None, None)
    assert await asyncio.create_task(anext(g)) == 2
    with pytest.raises(StopAsyncIteration):
        await asyncio.create_task(anext(g))
    assert not trace_manager.active_traces
    assert ids() == (0, 0, None, None)


@pytest.mark.asyncio
async def test_cancel(local_trace_runtime):
    @observe()
    async def g():
        yield 1
        await asyncio.sleep(10)
        yield 2

    gen = g()
    assert await anext(gen) == 1
    entered = asyncio.Event()

    @observe(name="consumer")
    async def consumer():
        before = ids()
        entered.set()
        with pytest.raises(asyncio.CancelledError):
            await anext(gen)
        assert ids() == before

    task = asyncio.create_task(consumer())
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    await task
    # Immediate cancellation finalization is #3301's scope. Closing
    # explicitly must not leave stale state or reactivate the caller.
    await gen.aclose()
    assert not trace_manager.active_traces
    assert ids() == (0, 0, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("cross_task", [False, True])
async def test_nested_observer_across_yield(
    local_trace_runtime, monkeypatch, cross_task, caplog
):
    from deepeval.tracing.tracing import Observer

    monkeypatch.setattr(trace_manager, "tracing_enabled", True)
    records = {}

    @observe(name="child")
    def child():
        records["child"] = ids()

    @observe(name="generator")
    async def gen():
        with Observer("agent", "nested"):
            records["nested"] = ids()
            yield 1
            records["resumed"] = ids()
            child()
            yield 2

    g = gen()
    assert await anext(g) == 1

    async def finish():
        assert await anext(g) == 2
        with pytest.raises(StopAsyncIteration):
            await anext(g)

    if cross_task:
        await asyncio.create_task(finish())
    else:
        await finish()
    assert not trace_manager.active_traces
    assert records["nested"] == records["resumed"]
    spans = local_trace_runtime.spans()
    assert spans["child"].parent.span_id == spans["nested"].context.span_id
    assert "Failed to detach context" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["anext", "athrow"])
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("depth", [1, 2])
async def test_externally_closed_nested_generator(
    local_trace_runtime, method, fresh, depth, caplog, monkeypatch
):
    from deepeval.tracing.tracing import Observer

    monkeypatch.setattr(trace_manager, "tracing_enabled", True)
    r = {}
    children = []

    @observe(name="child")
    def child():
        r["child"] = ids()

    @observe(name="inner")
    async def inner(level):
        if level > 1:
            g = inner(level - 1)
            children.append(g)
            yield await anext(g)
            await g.aclose()
        else:
            yield 1

    @observe(name="outer")
    async def outer():
        with Observer("agent", "middle"):
            r["middle"] = ids()
            g = inner(depth)
            children.append(g)
            try:
                yield await anext(g)
            except ValueError:
                pass
            child()
            yield 2

    g = outer()
    assert await anext(g) == 1
    assert ids() == (0, 0, None, None)
    for child_gen in reversed(children):
        await child_gen.aclose()
    assert ids() == (0, 0, None, None)
    a = anext(g) if method == "anext" else g.athrow(ValueError("resume"))
    assert await (asyncio.create_task(a) if fresh else a) == 2
    assert ids() == (0, 0, None, None)
    with pytest.raises(StopAsyncIteration):
        await anext(g)
    assert not trace_manager.active_traces
    spans = local_trace_runtime.spans()
    assert spans["child"].parent.span_id == spans["middle"].context.span_id
    assert "Failed to detach context" not in caplog.text


@pytest.mark.asyncio
async def test_interleaved_roots_and_athrow(local_trace_runtime, monkeypatch):
    monkeypatch.setattr(trace_manager, "tracing_enabled", True)
    r = {}

    @observe(name="gen")
    async def gen(label):
        r[label] = ids()
        try:
            yield 1
        except ValueError:
            pass
        assert ids() == r[label]
        yield 2

    a, b = gen("a"), gen("b")
    assert await anext(a) == 1
    assert await anext(b) == 1
    # Latest upstream explicitly says spans are current only while generator executes.
    assert ids() == (0, 0, None, None)
    assert r["a"][0] != r["b"][0]
    assert await a.athrow(ValueError("resume")) == 2
    assert await anext(b) == 2
    await a.aclose()
    await b.aclose()
    assert not trace_manager.active_traces


@pytest.mark.asyncio
async def test_spawned_task_does_not_register_its_scope_on_generator(
    local_trace_runtime, monkeypatch
):
    monkeypatch.setattr(trace_manager, "tracing_enabled", True)
    waiting = asyncio.Event()
    release = asyncio.Event()
    tasks = []
    r = {}

    @observe(name="background")
    async def background():
        r["background"] = ids()
        waiting.set()
        await release.wait()

    @observe(name="gen")
    async def gen():
        r["gen"] = ids()
        tasks.append(asyncio.create_task(background()))
        await asyncio.wait_for(waiting.wait(), timeout=5)
        yield 1
        assert ids() == r["gen"]
        release.set()
        await tasks[0]
        yield 2

    g = gen()
    assert await anext(g) == 1
    assert await anext(g) == 2
    await g.aclose()
    assert not trace_manager.active_traces
    assert ids() == (0, 0, None, None)


@pytest.mark.asyncio
async def test_closing_and_releasing_references(local_trace_runtime):
    import gc
    import weakref

    refs = []

    @observe()
    async def g():
        refs.append(weakref.ref(current_trace_context.get()))
        refs.append(weakref.ref(current_span_context.get()))
        try:
            yield 1
        finally:
            assert current_span_context.get() is not None

    it = g()
    assert await anext(it) == 1
    await it.aclose()
    gc.collect()
    assert all(r() is None for r in refs)
    assert not trace_manager.active_traces


@pytest.mark.asyncio
async def test_nested_generator_with_live_entry(
    local_trace_runtime, monkeypatch
):
    monkeypatch.setattr(trace_manager, "tracing_enabled", True)

    @observe(name="child")
    async def g():
        yield 1
        update_current_trace(metadata={"owner": "parent"})
        yield 2

    @observe(name="parent")
    async def parent():
        it = g()
        assert await anext(it) == 1
        assert await asyncio.create_task(anext(it)) == 2
        await asyncio.create_task(it.aclose())

    await parent()
    spans = local_trace_runtime.spans()
    assert json.loads(
        spans["parent"].attributes["confident.trace.metadata"]
    ) == {"owner": "parent"}
    assert "confident.trace.metadata" not in spans["child"].attributes


@pytest.mark.asyncio
async def test_nested_generator_closed_entry(local_trace_runtime, monkeypatch):
    monkeypatch.setattr(trace_manager, "tracing_enabled", True)

    @observe(name="child")
    async def g():
        yield 1
        update_current_trace(metadata={"owner": "parent"})
        yield 2

    @observe(name="parent")
    async def parent():
        it = g()
        assert await anext(it) == 1
        return it

    it = await parent()
    assert await asyncio.create_task(anext(it)) == 2
    await asyncio.create_task(it.aclose())
    spans = local_trace_runtime.spans()
    assert json.loads(
        spans["child"].attributes["confident.trace.metadata"]
    ) == {"owner": "parent"}


@pytest.mark.asyncio
async def test_parent_closes_during_generator_step(
    local_trace_runtime, monkeypatch
):
    monkeypatch.setattr(trace_manager, "tracing_enabled", True)
    entered = asyncio.Event()
    release = asyncio.Event()

    @observe(name="child")
    async def g():
        entered.set()
        await release.wait()
        update_current_trace(metadata={"owner": "parent"})
        yield 1

    @observe(name="parent")
    async def parent():
        it = g()
        step = asyncio.create_task(anext(it))
        await asyncio.wait_for(entered.wait(), timeout=5)
        return it, step

    it, step = await parent()
    release.set()
    assert await step == 1
    await it.aclose()
    spans = local_trace_runtime.spans()
    assert json.loads(
        spans["child"].attributes["confident.trace.metadata"]
    ) == {"owner": "parent"}


@pytest.mark.asyncio
async def test_closing_unstarted_and_repeated_operations(local_trace_runtime):
    @observe()
    async def gen():
        yield 1

    unstarted = gen()
    await unstarted.aclose()
    assert not trace_manager.active_traces
    assert not local_trace_runtime.spans()
    it = gen()
    assert await anext(it) == 1
    with pytest.raises(StopAsyncIteration):
        await anext(it)

    @observe()
    async def caller():
        before = ids()
        for _ in range(2):
            with pytest.raises(StopAsyncIteration):
                await anext(it)
            assert await it.athrow(ValueError("already done")) is None
            await it.aclose()
            assert ids() == before

    await caller()
    assert not trace_manager.active_traces
