import pytest

from deepeval.dataset import Golden
from deepeval.evaluate.utils import create_api_trace
from deepeval.test_case import RetrievedContextData, ToolCall
from deepeval.tracing.types import Trace, TraceSpanStatus


def _make_trace(**fields) -> Trace:
    return Trace(
        uuid="t",
        status=TraceSpanStatus.SUCCESS,
        root_spans=[],
        start_time=1.0,
        end_time=2.0,
        **fields,
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("expected_output", "Paris"),
        ("context", ["Paris is in France."]),
        ("retrieval_context", ["Paris is the capital of France."]),
        ("tools_called", [ToolCall(name="search")]),
        ("expected_tools", [ToolCall(name="search")]),
    ],
)
def test_create_api_trace_keeps_test_case_fields(field, value):
    trace_api = create_api_trace(
        _make_trace(**{field: value}), Golden(input="")
    )

    assert getattr(trace_api, field) == value


def test_create_api_trace_flattens_retrieved_context_data():
    trace = _make_trace()
    trace.retrieval_context = [
        RetrievedContextData(context="Paris is the capital.", source="wiki.md")
    ]

    trace_api = create_api_trace(trace, Golden(input=""))

    assert trace_api.retrieval_context == ["Paris is the capital."]
