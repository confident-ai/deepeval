from deepeval.classifiers.classifier.steps.trace import (
    _flatten_span_tree,
    construct_trace_dict,
)
from deepeval.classifiers.classifier.steps.truncate import SPAN_LIMIT
from deepeval.test_case import LLMTestCase
from deepeval.tracing.types import TraceSpanStatus


def test_flatten_span_tree_preserves_explicit_errored_status_without_error_message():
    root_span = {
        "name": "root",
        "type": "agent",
        "status": TraceSpanStatus.ERRORED,
        "error": None,
        "children": [
            {
                "name": "string_errored",
                "type": "tool",
                "status": "ERRORED",
            },
            {
                "name": "lowercase_errored",
                "type": "llm",
                "status": "errored",
                "error": "",
            },
            {
                "name": "error_field_only",
                "type": "tool",
                "status": TraceSpanStatus.SUCCESS,
                "error": "tool timeout",
            },
            {
                "name": "ok_span",
                "type": "tool",
                "status": TraceSpanStatus.SUCCESS,
            },
        ],
    }

    flattened = _flatten_span_tree(root_span, [])
    statuses = {span["name"]: span["status"] for span in flattened}

    assert statuses == {
        "root": "ERRORED",
        "string_errored": "ERRORED",
        "lowercase_errored": "ERRORED",
        "error_field_only": "ERRORED",
        "ok_span": "SUCCESS",
    }


def test_errored_span_without_error_message_keeps_top_selection_priority():
    filler_children = [
        {"name": f"ok_{i}", "type": "custom", "status": "SUCCESS"}
        for i in range(SPAN_LIMIT)
    ]
    filler_children.append(
        {
            "name": "failed_without_error_text",
            "type": "custom",
            "status": TraceSpanStatus.ERRORED,
            "error": None,
        }
    )

    test_case = LLMTestCase(input="hi", actual_output="bye")
    test_case._trace_dict = {
        "name": "agent_root",
        "type": "agent",
        "status": "SUCCESS",
        "children": filler_children,
    }

    trace_dict = construct_trace_dict(test_case)
    selected = trace_dict["spans"]

    assert len(selected) == SPAN_LIMIT
    errored = [s for s in selected if s["name"] == "failed_without_error_text"]
    assert len(errored) == 1
    assert errored[0]["status"] == "ERRORED"
