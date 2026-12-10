"""AgentJudge: the judge agent's loop, tools and evaluator catalog, driven by a
scripted model that plays the agent's turns. Evaluators the scripts run are
deterministic, so the judge's model replies are only the agent's actions."""

import json
from typing import List, Optional, Union

import pytest

from deepeval.errors import DeepEvalError
from deepeval.metrics.agent_judge import AgentJudge
from deepeval.metrics.agent_judge.agent_judge import _converter
from deepeval.semantic_layer.evaluator import EvaluatorEvalMode, EvaluatorTarget
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    ToolCall,
    Turn,
)
from tests.test_metrics.system_one_fakes import (
    CannedLLM,
    FakeSystemOneModel,
    ScriptedLLM,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("DEEPEVAL_MODE", "DEEPEVAL_EVAL_MODE", "TYPESAFE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DEEPEVAL_DISABLE_LEGACY_KEYFILE", "1")
    yield


def call(tool, thought="next", **arguments):
    return json.dumps(
        {"thought": thought, "tool": tool, "arguments": json.dumps(arguments)}
    )


def verdict(score, reason="because"):
    return json.dumps(
        {"thought": "done", "tool": None, "score": score, "reason": reason}
    )


def judge(replies, **kwargs):
    model = ScriptedLLM(replies)
    metric = AgentJudge(
        name="Answer",
        prompt="evaluate whether the answer is exactly right",
        model=model,
        **kwargs,
    )
    return metric, model


SINGLE = LLMTestCase(input="2+2?", actual_output="4", expected_output="4")


@pytest.mark.parametrize("async_mode", [False, True])
def test_single_turn_run_reads_finds_describes_runs_and_scores(async_mode):
    metric, model = judge(
        [
            call("read_test_case"),
            call("find_evaluators", concern="correctness"),
            call("describe_evaluator", name="exact_match"),
            call("run_evaluator", name="exact_match"),
            verdict(1.0, "exact_match scored 1.0."),
        ],
        async_mode=async_mode,
    )

    assert metric.measure(SINGLE, _show_indicator=False) == 1.0
    assert metric.target is EvaluatorTarget.SINGLE_TURN
    assert metric.reason == "exact_match scored 1.0."
    assert metric.success is True
    assert len(model.prompts) == 5

    tools = [s.get("tool") for s in _steps(model)]
    assert tools == [
        "read_test_case",
        "find_evaluators",
        "describe_evaluator",
        "run_evaluator",
    ]
    read, found, described, ran = (s["result"] for s in _steps(model))
    assert json.loads(read)["actual_output"] == "4"
    assert "exact_match" in [e["name"] for e in json.loads(found)["evaluators"]]
    assert json.loads(described)["eval_mode"]["value"] == "deterministic"
    assert json.loads(ran)["score"] == 1.0
    # Each step sees the results so far.
    assert '"run_evaluator"' in model.prompts[-1]


def test_tool_errors_go_back_to_the_agent():
    metric, model = judge(
        [
            call("no_such_tool"),
            json.dumps(
                {"thought": "x", "tool": "read_test_case", "arguments": "{"}
            ),
            call("run_evaluator", name="prompt_alignment"),
            call("run_evaluator", name="json_correctness"),
            call("run_evaluator", name="exact_match", arguments={"nope": 1}),
            verdict(0.5),
        ],
        max_steps=6,
    )
    metric.measure(SINGLE, _show_indicator=False)

    errors = [json.loads(s["result"])["error"] for s in _steps(model)]
    assert "Unknown tool" in errors[0]
    assert "not valid JSON" in errors[1]
    assert "Missing required arguments ['prompt_instructions']" in errors[2]
    assert "expected_schema" in errors[3]
    assert "Unknown arguments ['nope']" in errors[4]
    assert metric.score == 0.5 and metric.error is None


def test_evaluator_arguments_are_converted_from_json():
    metric, model = judge(
        [
            call(
                "run_evaluator",
                name="pattern_match",
                arguments={"pattern": "^[0-9]+$"},
            ),
            verdict(1.0),
        ]
    )
    metric.measure(SINGLE, _show_indicator=False)
    assert json.loads(_steps(model)[0]["result"])["score"] == 1.0


def test_last_step_must_be_a_verdict():
    metric, model = judge([call("read_test_case")], max_steps=2)
    with pytest.raises(DeepEvalError, match="no verdict within max_steps=2"):
        metric.measure(SINGLE, _show_indicator=False)
    assert "You have no steps left" in model.prompts[-1]
    assert "You have no steps left" not in model.prompts[0]


def test_verdict_is_clamped_and_strict_mode_applies():
    metric, _ = judge([verdict(1.7)])
    assert metric.measure(SINGLE, _show_indicator=False) == 1.0

    strict, _ = judge([verdict(0.9)], strict_mode=True)
    assert strict.measure(SINGLE, _show_indicator=False) == 0


def test_find_evaluators_hides_ones_the_test_case_cannot_feed():
    metric, model = judge(
        [call("find_evaluators", concern="correctness"), verdict(0.0)]
    )
    metric.measure(
        LLMTestCase(input="q", actual_output="a"), _show_indicator=False
    )
    found = json.loads(_steps(model)[0]["result"])
    assert "exact_match" not in [e["name"] for e in found["evaluators"]]
    assert found["cannot_run_on_this_test_case"]["exact_match"] == (
        "needs expected_output"
    )


def test_conversation_gets_conversation_tools():
    convo = ConversationalTestCase(
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content="hello"),
        ],
        scenario="greeting",
    )
    metric, model = judge([call("read_conversation", start=1), verdict(0.8)])
    metric.measure(convo, _show_indicator=False)

    assert metric.target is EvaluatorTarget.MULTI_TURN
    read = json.loads(_steps(model)[0]["result"])
    assert read["total_turns"] == 2
    assert [t["content"] for t in read["turns"]] == ["hello"]
    assert read["scenario"] == "greeting"
    assert '"read_test_case"' not in model.prompts[0]


def test_trace_gets_span_tools():
    traced = LLMTestCase(input="q", actual_output="a")
    traced._trace_dict = {
        "name": "agent",
        "type": "agent",
        "children": [
            {"name": "search", "type": "tool", "input": "q", "children": []}
        ],
    }
    metric, model = judge(
        [call("list_spans"), call("read_span", id="0.0"), verdict(0.7)]
    )
    metric.measure(traced, _show_indicator=False)

    assert metric.target is EvaluatorTarget.TRAJECTORY
    spans, span = (json.loads(s["result"]) for s in _steps(model))
    assert [(s["id"], s["depth"], s["name"]) for s in spans] == [
        ("0", 0, "agent"),
        ("0.0", 1, "search"),
    ]
    assert span == {"name": "search", "type": "tool", "input": "q"}


def test_catalog_offers_only_what_the_configured_models_can_run():
    without = AgentJudge(name="x", prompt="p", model=CannedLLM())
    assert "jev_eval" not in without.available_evaluators
    assert "decision_model" in without.unavailable_evaluators["jev_eval"]
    assert (
        without.available_evaluators["faithfulness"].eval_mode
        is EvaluatorEvalMode.LLM
    )

    with_decision = AgentJudge(
        name="x",
        prompt="p",
        model=CannedLLM(),
        decision_model=FakeSystemOneModel(),
    )
    assert "decision_model" not in with_decision.unavailable_evaluators.get(
        "jev_eval", ""
    )
    assert "faithfulness" in with_decision.available_evaluators


def test_global_eval_mode_the_models_cannot_run_does_not_break_evaluators(
    monkeypatch,
):
    monkeypatch.setenv("DEEPEVAL_EVAL_MODE", "system_one")
    metric = AgentJudge(name="x", prompt="p", model=CannedLLM())
    assert (
        metric.available_evaluators["faithfulness"].eval_mode
        is EvaluatorEvalMode.LLM
    )


def _steps(model):
    """The tool-call steps of the run, read from the history in the judge's
    last prompt, which holds every earlier step in full."""
    prompt = model.prompts[-1]
    start = prompt.index("(oldest first):\n") + len("(oldest first):\n")
    history = prompt[start : prompt.index("\n\n**", start)]
    return [s for s in json.loads(history) if "tool" in s]


class _Ran:
    """Stands in for an evaluator after it ran."""

    def __init__(self, cost, input_tokens, output_tokens, model=None):
        self.evaluation_cost = cost
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model = model
        self.using_native_model = True
        self.score, self.success, self.reason, self.error = (
            1.0,
            True,
            "ok",
            None,
        )


def test_evaluator_cost_and_tokens_count_toward_the_judge():
    metric = AgentJudge(name="x", prompt="p", model=CannedLLM())
    metric.evaluation_cost, metric.input_tokens, metric.output_tokens = (
        0.5,
        10,
        2,
    )

    metric._evaluator_result(_Ran(0.25, 100, 20))
    assert metric.evaluation_cost == 0.75
    assert (metric.input_tokens, metric.output_tokens) == (110, 22)

    # A run with no model and no cost leaves the totals alone.
    metric._evaluator_result(_Ran(None, None, None))
    assert metric.evaluation_cost == 0.75

    # A model call with unknown pricing makes the total unknown.
    unpriced = _Ran(None, None, None, model=CannedLLM())
    unpriced.using_native_model = False
    metric._evaluator_result(unpriced)
    assert metric.evaluation_cost is None


@pytest.mark.parametrize("run_async", [False, True])
def test_evaluate_runs_the_judge_end_to_end(tmp_path, monkeypatch, run_async):
    from deepeval import evaluate
    from deepeval.evaluate.configs import AsyncConfig, DisplayConfig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    metric, _ = judge(
        [call("run_evaluator", name="exact_match"), verdict(1.0, "matched")]
    )
    result = evaluate(
        test_cases=[SINGLE],
        metrics=[metric],
        display_config=DisplayConfig(show_indicator=False, print_results=False),
        async_config=AsyncConfig(run_async=run_async),
    )
    data = result.test_results[0].metrics_data[0]
    assert (data.score, data.reason, data.error) == (1.0, "matched", None)


def test_converter_preserves_none_for_optional_types():
    _, str_opt = _converter(Optional[str])
    assert str_opt(None) is None
    assert str_opt("hello") == "hello"

    _, list_opt = _converter(Optional[List[str]])
    assert list_opt(None) is None
    assert list_opt(["a"]) == ["a"]

    _, union_opt = _converter(Optional[Union[int, List[str]]])
    assert union_opt(None) is None
    assert union_opt(3) == 3
    assert union_opt(["a"]) == ["a"]

    _, non_opt_list = _converter(List[str])
    with pytest.raises(ValueError):
        non_opt_list(None)

    _, non_opt_str = _converter(str)
    with pytest.raises(ValueError):
        non_opt_str(None)
    assert non_opt_str("hello") == "hello"

    _, non_opt_union = _converter(Union[int, List[str]])
    with pytest.raises(ValueError):
        non_opt_union(None)

    _, non_opt_str_union = _converter(Union[str, int])
    with pytest.raises(ValueError):
        non_opt_str_union(None)

    with pytest.raises(ValueError):
        non_opt_list([None])

    with pytest.raises(ValueError):
        list_opt([None])

    _, list_of_opt_str = _converter(List[Optional[str]])
    assert list_of_opt_str([None, "a"]) == [None, "a"]


def test_optional_null_evaluator_arguments_are_preserved():
    metric = AgentJudge(name="x", prompt="p", model=CannedLLM())
    task_eval = metric._build_evaluator(
        {"name": "task_completion", "arguments": {"task": None}},
        is_async=False,
    )
    assert task_eval.task is None
    assert task_eval._is_task_provided is False

    with pytest.raises(ValueError, match="expected a string"):
        metric._build_evaluator(
            {"name": "pattern_match", "arguments": {"pattern": None}},
            is_async=False,
        )

    traced = LLMTestCase(
        input="remove temp file",
        actual_output="done",
        tools_called=[ToolCall(name="rm_rf")],
    )
    judge_metric, model = judge(
        [
            call(
                "run_evaluator",
                name="tool_permission",
                arguments={"allowed_tools": None, "denied_tools": ["rm_rf"]},
            ),
            verdict(0.0, "denied tool called"),
        ]
    )
    assert judge_metric.measure(traced, _show_indicator=False) == 0.0
    ran = json.loads(_steps(model)[0]["result"])
    assert "error" not in ran
    assert ran["score"] == 0.0


def test_read_conversation_handles_null_and_negative_bounds():
    convo = ConversationalTestCase(
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content="hello"),
        ]
    )
    metric, model = judge(
        [
            call("read_conversation", start=None, end=1),
            call("read_conversation", start=1, end=None),
            call("read_conversation", start=-1),
            verdict(1.0, "read ok"),
        ]
    )
    assert metric.measure(convo, _show_indicator=False) == 1.0

    steps = [json.loads(s["result"]) for s in _steps(model)]
    assert [(t["index"], t["content"]) for t in steps[0]["turns"]] == [
        (0, "hi")
    ]
    assert [(t["index"], t["content"]) for t in steps[1]["turns"]] == [
        (1, "hello")
    ]
    assert [(t["index"], t["content"]) for t in steps[2]["turns"]] == [
        (1, "hello")
    ]
