import pytest
from bencheval.integrations.crewai import instrument_crewai
from bencheval.integrations.crewai.handler import reset_crewai_instrumentation
from bencheval.tracing.tracing import trace_manager

# Import the context variables to reset them
from bencheval.tracing.context import current_trace_context, current_span_context
from bencheval.tracing.trace_test_manager import trace_testing_manager


@pytest.fixture(scope="session", autouse=True)
def _setup_crewai_instrumentation():
    instrument_crewai()
    yield
    # Add any cleanup code here if needed


@pytest.fixture(autouse=True)
def _clear_traces_between_tests():
    trace_manager.clear_traces()
    trace_testing_manager.test_dict = None
    reset_crewai_instrumentation()
    current_trace_context.set(None)
    current_span_context.set(None)

    yield
    trace_manager.clear_traces()
    reset_crewai_instrumentation()
    current_trace_context.set(None)
    current_span_context.set(None)
