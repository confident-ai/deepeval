import pytest
from agents import add_trace_processor
from bencheval.openai_agents.callback_handler import BenchEvalTracingProcessor


@pytest.fixture(scope="session", autouse=True)
def _install_bencheval_tracer():
    # guard in case something else already registered it
    try:
        from openai.agents.provider import trace_processors

        if any(
            isinstance(tp, BenchEvalTracingProcessor) for tp in trace_processors
        ):
            yield
            return
    except Exception:
        pass

    proc = BenchEvalTracingProcessor()
    add_trace_processor(proc)
    yield
    # if the SDK exposes a remove API, you could remove here
