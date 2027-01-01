"""AgentJudge: the judge agent's loop, tools and evaluator catalog, driven by a
scripted model that plays the agent's turns. Evaluators the scripts run are
deterministic, so the judge's model replies are only the agent's actions."""

import json

import pytest

from deepeval.errors import DeepEvalError, ToolCallingUnsupportedError
from deepeval.metrics.agent_judge import AgentJudge
from deepeval.metrics.g_eval import Rubric
from deepeval.models import LLMToolCall, LLMToolResponse
from deepeval.semantic_layer.evaluator import EvaluatorEvalMode, EvaluatorTarget
from deepeval.test_case import Audio, ConversationalTestCase, LLMTestCase, Turn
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


def band_verdict(band, score, reason="because"):
    return json.dumps(
        {
            "thought": "done",
            "tool": None,
            "band": band,
            "score": score,
            "reason": reason,
        }
    )


RUBRIC = [
    Rubric(score_range=(5, 10), expected_outcome="Right"),
    Rubric(score_range=(0, 4), expected_outcome="Wrong"),
]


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


def test_a_rubric_verdict_without_a_band_goes_back_to_the_agent():
    metric, model = judge(
        [verdict(0.97), band_verdict("0 to 0.4", 0.97)], rubric=RUBRIC
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.4
    error = json.loads(_steps(model)[0]["result"])["error"]
    assert "one of: '0 to 0.4', '0.5 to 1'" in error
    assert "- 0 to 0.4: Wrong\n- 0.5 to 1: Right" in model.prompts[0]
    assert "(band 0 to 0.4)" in metric.verbose_logs


def test_a_last_verdict_without_a_band_keeps_its_score():
    metric, _ = judge([verdict(0.97)], rubric=RUBRIC, max_steps=1)
    assert metric.measure(SINGLE, _show_indicator=False) == 0.97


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


def test_conversation_turns_leave_out_their_audio():
    convo = ConversationalTestCase(
        turns=[
            Turn(
                role="assistant",
                content="hello",
                audio=Audio.from_bytes(b"\x00" * 4000, "audio/wav"),
            ),
            Turn(role="user", content="hi"),
        ]
    )
    metric, model = judge([call("read_conversation"), verdict(0.8)])
    metric.measure(convo, _show_indicator=False)

    voiced, silent = json.loads(_steps(model)[0]["result"])["turns"]
    assert "audio" not in voiced and voiced["has_audio"] is True
    assert "has_audio" not in silent


def test_a_long_field_is_read_in_pieces():
    long_input = "a" * 5000 + "b" * 1000
    metric, model = judge(
        [
            call("read_test_case"),
            call("read_test_case", field="input"),
            call("read_test_case", field="input", offset=4500),
            verdict(0.5),
        ]
    )
    metric.measure(
        LLMTestCase(input=long_input, actual_output="ok"), _show_indicator=False
    )

    whole, first, second = (json.loads(s["result"]) for s in _steps(model))
    assert "cut short" in whole["note"]
    assert first["total_chars"] == 6000 and first["next_offset"] == 4500
    assert first["text"] == long_input[:4500]
    assert "offset 4500" in first["note"]
    assert second["text"] == long_input[4500:]
    assert "next_offset" not in second and "note" not in second


def test_only_the_fields_the_test_case_has_are_offered():
    metric, model = judge(
        [call("read_test_case", field="context"), verdict(0.5)]
    )
    metric.measure(
        LLMTestCase(input="q", actual_output="a"), _show_indicator=False
    )

    assert "Read every field the test case has: input, actual_output." in (
        model.prompts[0]
    )
    missing = json.loads(_steps(model)[0]["result"])
    assert missing["error"].endswith("Fields: input, actual_output.")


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


def test_the_span_outline_shows_times_and_status_when_the_trace_has_them():
    traced = LLMTestCase(input="q", actual_output="a")
    traced._trace_dict = {
        "name": "agent",
        "type": "agent",
        "start_time": "2027-05-10T09:00:00+00:00",
        "status": "SUCCESS",
        "children": [
            {
                "name": "search",
                "type": "tool",
                "status": "ERRORED",
                "children": [],
            }
        ],
    }
    metric, model = judge([call("list_spans"), verdict(0.7)])
    metric.measure(traced, _show_indicator=False)

    [outline] = (json.loads(s["result"]) for s in _steps(model))
    assert outline[0]["start_time"] == "2027-05-10T09:00:00+00:00"
    assert outline[0]["status"] == "SUCCESS"
    assert outline[1]["status"] == "ERRORED" and "start_time" not in outline[1]


def test_a_long_span_field_is_read_in_pieces():
    results = [{"flight": i, "price": 100 + i} for i in range(400)]
    traced = LLMTestCase(input="q", actual_output="a")
    traced._trace_dict = {
        "name": "agent",
        "type": "agent",
        "children": [
            {
                "name": "search",
                "type": "tool",
                "output": results,
                "children": [],
            }
        ],
    }
    metric, model = judge(
        [
            call("read_span", id="0.0"),
            call("read_span", id="0.0", field="output"),
            call("read_span", id="0.0", field="output", offset=3600),
            call("read_span", id="0.0", field="nope"),
            verdict(0.5),
        ]
    )
    metric.measure(traced, _show_indicator=False)

    preview, first, second, missing = (
        json.loads(s["result"]) for s in _steps(model)
    )
    text = json.dumps(results)
    assert "['output'] are cut short" in preview["note"]
    end = first["next_offset"]
    assert (
        first["text"] == text[:end]
        and len(json.dumps(first["text"])) - 2 <= 4500
    )
    assert f"and offset {end} to read on" in first["note"]
    assert "read_span with id '0.0' and field 'output'" in first["note"]
    assert second["text"].startswith(text[3600:3700])
    assert "no 'nope' field" in missing["error"]


def test_a_span_list_is_queried_exactly():
    flights = [
        {"no": "A1", "stops": 0, "price": 310.5, "fare": {"cls": "Main"}},
        {"no": "B2", "stops": 1, "price": 120.0, "fare": {"cls": "Basic"}},
        {"no": "C3", "stops": 0, "price": 299.9, "fare": {"cls": "Main"}},
        {"no": "D4", "stops": 0, "price": 305.0, "fare": {"cls": "Basic"}},
    ]
    traced = LLMTestCase(input="q", actual_output="a")
    traced._trace_dict = {
        "name": "agent",
        "type": "agent",
        "children": [
            {
                "name": "search",
                "type": "tool",
                "output": json.dumps({"results": flights}),
                "children": [],
            }
        ],
    }
    where = [{"key": "stops", "op": "=", "value": "0"}]
    metric, model = judge(
        [
            call(
                "query_span",
                id="0.0",
                field="output",
                path="results",
                where=where,
                sort_by="price",
                keys=["no", "price"],
                limit=2,
            ),
            call(
                "query_span",
                id="0.0",
                field="output",
                path="results",
                where=[{"key": "fare.cls", "op": "contains", "value": "basic"}],
            ),
            call("query_span", id="0.0", field="output"),
            call("query_span", id="0.0", field="output", path="nope"),
            verdict(0.5),
        ]
    )
    metric.measure(traced, _show_indicator=False)

    cheapest, basic, not_list, missing = (
        json.loads(s["result"]) for s in _steps(model)
    )
    assert cheapest["items"] == [
        {"no": "C3", "price": 299.9},
        {"no": "D4", "price": 305.0},
    ]
    assert cheapest["matched"] == 3 and cheapest["of"] == 4
    assert "1 more matching items" in cheapest["note"]
    assert [f["no"] for f in basic["items"]] == ["B2", "D4"]
    assert "keys here: results" in not_list["error"]
    assert "No 'nope'" in missing["error"]


def test_a_passing_verdict_cannot_follow_a_recorded_mismatch():
    metric, model = judge(
        [
            call(
                "cross_check",
                claim="answer is 4",
                stated="4",
                found="5",
                matches=False,
            ),
            verdict(0.9),
            call(
                "cross_check",
                claim="answer is 4",
                stated="4",
                found="4",
                matches=True,
            ),
            call(
                "cross_check",
                claim="units",
                stated="none",
                found="cm",
                matches=False,
            ),
            verdict(0.2),
        ]
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.2

    first, refused, corrected, units = _steps(model)
    assert json.loads(first["result"])["not_matching"] == ["answer is 4"]
    assert (
        "do not match: ['answer is 4']"
        in json.loads(refused["result"])["error"]
    )
    assert json.loads(corrected["result"])["not_matching"] == []
    assert json.loads(units["result"])["checks"] == 2


def test_a_last_passing_verdict_over_a_mismatch_fails():
    metric, _ = judge(
        [
            call(
                "cross_check",
                claim="seat",
                stated="window",
                found="22E, a middle seat",
                matches=False,
            ),
            band_verdict("0.5 to 1", 0.9),
        ],
        rubric=RUBRIC,
        max_steps=2,
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.4
    assert metric.steps[-1]["band"] == "0 to 0.4"
    assert metric.reason == (
        "Fails because these checks did not match: seat (stated: window; "
        "found: 22E, a middle seat)."
    )


def test_a_last_passing_verdict_over_a_mismatch_fails_even_at_zero_threshold():
    metric, model = judge(
        [
            call(
                "cross_check",
                claim="seat",
                stated="window",
                found="22E, a middle seat",
                matches=False,
            ),
            verdict(0.9),
        ],
        threshold=0.0,
        max_steps=2,
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.0
    assert metric.success is False
    assert metric.is_successful() is False
    assert "Fails because these checks did not match: seat" in metric.reason

    # A subsequent clean run on the same metric instance resets mismatch state.
    model.replies = [verdict(0.0, "clean pass at threshold 0")]
    assert metric.measure(SINGLE, _show_indicator=False) == 0.0
    assert metric.success is True
    assert metric.is_successful() is True


@pytest.mark.parametrize("show_indicator", [False, True])
def test_cached_mismatch_failure_at_zero_threshold_stays_failed_in_evaluate(
    tmp_path, monkeypatch, show_indicator
):
    from deepeval import evaluate
    from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
    from deepeval.test_run.cache import global_test_run_cache_manager

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".deepeval").mkdir()
    monkeypatch.setattr(global_test_run_cache_manager, "cached_test_run", None)
    monkeypatch.setattr(
        global_test_run_cache_manager, "temp_cached_test_run", None
    )

    metric, _ = judge(
        [
            call(
                "cross_check",
                claim="seat",
                stated="window",
                found="22E, a middle seat",
                matches=False,
            ),
            verdict(0.9),
        ],
        threshold=0.0,
        max_steps=2,
        use_default_decision_models=False,
    )
    first = evaluate(
        [SINGLE],
        [metric],
        async_config=AsyncConfig(run_async=True),
        cache_config=CacheConfig(use_cache=False, write_cache=True),
        display_config=DisplayConfig(
            show_indicator=show_indicator, print_results=False
        ),
    )
    assert first.test_results[0].success is False
    assert first.test_results[0].metrics_data[0].score == 0.0
    assert first.test_results[0].metrics_data[0].success is False

    global_test_run_cache_manager.cached_test_run = None
    global_test_run_cache_manager.temp_cached_test_run = None
    cached_metric, cached_model = judge(
        [verdict(1.0, "should not be invoked on cache hit")],
        threshold=0.0,
        max_steps=2,
        use_default_decision_models=False,
    )
    second = evaluate(
        [SINGLE],
        [cached_metric],
        async_config=AsyncConfig(run_async=True),
        cache_config=CacheConfig(use_cache=True, write_cache=True),
        display_config=DisplayConfig(
            show_indicator=show_indicator, print_results=False
        ),
    )
    assert len(cached_model.prompts) == 0
    assert second.test_results[0].success is False
    assert second.test_results[0].metrics_data[0].score == 0.0
    assert second.test_results[0].metrics_data[0].success is False


def test_a_last_passing_verdict_over_a_mismatch_keeps_boundary_rubric_band():
    boundary_rubric = [
        Rubric(score_range=(0, 5), expected_outcome="Wrong"),
        Rubric(score_range=(6, 10), expected_outcome="Right"),
    ]
    metric, _ = judge(
        [
            call(
                "cross_check",
                claim="seat",
                stated="window",
                found="22E, a middle seat",
                matches=False,
            ),
            band_verdict("0.6 to 1", 0.9),
        ],
        rubric=boundary_rubric,
        threshold=0.5,
        max_steps=2,
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.49
    assert metric.steps[-1]["band"] == "0 to 0.5"
    assert metric.success is False

    # When threshold sits just above band lower bound, clamp inside band below threshold.
    narrow_rubric = [
        Rubric(score_range=(0, 4), expected_outcome="Low"),
        Rubric(score_range=(5, 7), expected_outcome="Mid"),
        Rubric(score_range=(8, 10), expected_outcome="High"),
    ]
    metric_narrow, _ = judge(
        [
            call(
                "cross_check",
                claim="seat",
                stated="window",
                found="22E",
                matches=False,
            ),
            band_verdict("0.8 to 1", 0.9),
        ],
        rubric=narrow_rubric,
        threshold=0.505,
        max_steps=2,
    )
    assert metric_narrow.measure(SINGLE, _show_indicator=False) == 0.5
    assert metric_narrow.steps[-1]["band"] == "0.5 to 0.7"
    assert metric_narrow.success is False


def test_a_native_passing_verdict_over_a_mismatch_goes_back_to_the_agent():
    metric, model = native_judge(
        [
            [
                use(
                    "cross_check",
                    claim="seat",
                    stated="window",
                    found="22E",
                    matches=False,
                )
            ],
            [give_band("0.5 to 1", 0.9)],
            [give_band("0 to 0.4", 0.3)],
        ],
        rubric=RUBRIC,
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.3
    refused = model.requests[2]["messages"][-1]
    assert "do not match: ['seat']" in refused["content"]


def test_an_unknown_evaluator_filter_is_an_error_not_an_empty_list():
    metric, model = judge(
        [
            call("find_evaluators", concern="response_latency"),
            call("find_evaluators", system="telephony"),
            verdict(0.5),
        ]
    )
    metric.available_evaluators = {
        "response_latency": None,
        **metric.available_evaluators,
    }
    metric.measure(SINGLE, _show_indicator=False)

    by_name, system = (json.loads(s["result"]) for s in _steps(model))
    assert (
        "'response_latency' is an evaluator, not a concern" in by_name["error"]
    )
    assert "timing" in by_name["error"]
    assert "Unknown system 'telephony'" in system["error"]
    assert "voice" in system["error"]


def test_calculate_does_arithmetic_and_dates_and_nothing_else():
    metric, model = judge(
        [
            call(
                "calculate",
                expression='days_between("2027-04-02", "2027-05-12T09:00:00Z")',
            ),
            call("calculate", expression='add_days("2027-04-02", 45)'),
            call("calculate", expression="round(229.87 * 0.85 * 1.1, 2)"),
            call("calculate", expression='__import__("os").getcwd()'),
            call("calculate", expression='"x" * 999999999'),
            call("calculate", expression="round(1, -9999999999)"),
            verdict(0.5),
        ]
    )
    metric.measure(SINGLE, _show_indicator=False)

    days, later, amount, refused, text, digits = (
        json.loads(s["result"]) for s in _steps(model)
    )
    assert days["result"] == 40
    assert later["result"] == "2027-05-17"
    assert amount["result"] == 214.93
    assert "not allowed" in refused["error"]
    assert "only numbers" in text["error"]
    assert "between -15 and 15" in digits["error"]


def test_reading_a_span_that_errored_is_not_a_failed_step():
    traced = LLMTestCase(input="q", actual_output="a")
    traced._trace_dict = {
        "name": "agent",
        "type": "agent",
        "children": [
            {
                "name": "search",
                "type": "tool",
                "error": "Search timed out",
                "children": [],
            }
        ],
    }
    metric, _ = judge(
        [call("read_span", id="0.0"), call("read_span", id="9"), verdict(0.5)]
    )
    metric.measure(traced, _show_indicator=False)

    errored_span, missing_span = metric.steps[:2]
    assert errored_span["status"] == "done"
    assert missing_span["status"] == "failed"


def test_a_repeated_call_points_back_instead_of_running_again():
    metric, model = judge(
        [
            call("calculate", expression="2 + 2"),
            call("calculate", expression="2 + 2"),
            call("calculate", expression="2 + 3"),
            verdict(0.5),
        ]
    )
    metric.measure(SINGLE, _show_indicator=False)

    first, again, other = (json.loads(s["result"]) for s in _steps(model))
    assert first["result"] == 4
    assert "already made this exact call at step 1" in again["note"]
    assert other["result"] == 5


def test_a_cross_check_changed_back_is_recorded_again():
    seat = dict(claim="seat", stated="window", found="22E")
    metric, _ = judge(
        [
            call("cross_check", **seat, matches=False),
            call("cross_check", **seat, matches=True),
            call("cross_check", **seat, matches=False),
            verdict(0.2),
        ]
    )
    metric.measure(SINGLE, _show_indicator=False)

    assert metric._mismatches() == ["seat"]


def test_a_long_turn_is_read_in_pieces():
    long_reply = "x" * 3000 + "y" * 2000
    convo = ConversationalTestCase(
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content=long_reply),
        ]
    )
    metric, model = judge(
        [
            call("read_conversation"),
            call("read_conversation", turn=1),
            call("read_conversation", turn=1, offset=4500),
            call("read_conversation", turn=5),
            verdict(0.5),
        ]
    )
    metric.measure(convo, _show_indicator=False)

    listing, first, second, missing = (
        json.loads(s["result"]) for s in _steps(model)
    )
    assert "Turns [1] are cut short" in listing["note"]
    assert first["text"] == long_reply[:4500] and first["field"] == "content"
    assert second["text"] == long_reply[4500:]
    assert "note" not in second
    assert "No turn 5" in missing["error"]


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


def test_evaluator_results_show_what_was_flagged_but_not_pass_or_fail():
    metric = AgentJudge(name="x", prompt="p", model=CannedLLM())
    ran = _Ran(None, None, None)
    slow = {
        "type": "response_latency",
        "turn": 3,
        "start_time": 12.5,
        "duration_seconds": 6.1,
        "offset_seconds": 0.2,
        "mark": "range",
        "timing_source": "call_recording",
    }
    ran.score_breakdown = {"events": [slow] * 25}

    result = metric._evaluator_result(ran)
    assert "success" not in result
    assert result["flagged"][0] == {
        "type": "response_latency",
        "turn": 3,
        "start_time": 12.5,
        "duration_seconds": 6.1,
    }
    assert len(result["flagged"]) == 20 and result["flagged_total"] == 25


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


##############################################
# Native tool calling
##############################################


class ToolScriptedLLM(ScriptedLLM):
    """Plays the agent's turns through native tool calls. Each turn is a list
    of `use(...)` / `give(...)` calls, or a string for a reply that calls no
    tool. JSON `replies` serve the fallback loop when tools are rejected."""

    def __init__(self, turns, replies=("{}",), reject=False):
        super().__init__(list(replies), name="tool-llm")
        self.turns = list(turns)
        self.reject = reject
        self.requests = []

    def supports_tool_calling(self):
        return True

    def generate_with_tools(self, messages, tools, tool_choice=None):
        self.requests.append(
            {
                "messages": [dict(m) for m in messages],
                "tools": [t["function"]["name"] for t in tools],
                "tool_choice": tool_choice,
            }
        )
        if self.reject:
            raise ToolCallingUnsupportedError("tools are not supported")
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            message = {"role": "assistant", "content": turn}
            return LLMToolResponse(message=message, content=turn), 0.01
        calls = [
            LLMToolCall(
                id=f"call-{len(self.requests)}-{i}", name=n, arguments=a
            )
            for i, (n, a) in enumerate(turn)
        ]
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        return (
            LLMToolResponse(message=message, content="next", tool_calls=calls),
            0.01,
        )

    async def a_generate_with_tools(self, messages, tools, tool_choice=None):
        return self.generate_with_tools(messages, tools, tool_choice)


def use(tool, **arguments):
    return tool, json.dumps(arguments)


def give(score, reason="because"):
    return "give_verdict", json.dumps({"score": score, "reason": reason})


def give_band(band, score, reason="because"):
    return "give_verdict", json.dumps(
        {"reason": reason, "band": band, "score": score}
    )


def native_judge(turns, **kwargs):
    model = ToolScriptedLLM(turns, **kwargs.pop("model_kwargs", {}))
    metric = AgentJudge(
        name="Answer",
        prompt="evaluate whether the answer is exactly right",
        model=model,
        **kwargs,
    )
    return metric, model


@pytest.mark.parametrize("async_mode", [False, True])
def test_native_run_calls_tools_and_gives_a_verdict(async_mode):
    metric, model = native_judge(
        [
            [use("read_test_case")],
            [use("run_evaluator", name="exact_match")],
            [give(1.0, "exact_match scored 1.0.")],
        ],
        async_mode=async_mode,
    )

    assert metric.measure(SINGLE, _show_indicator=False) == 1.0
    assert metric.reason == "exact_match scored 1.0."
    assert model.prompts == []  # no JSON-loop calls
    assert "Tool calls: native" in metric.verbose_logs

    first, second, _ = model.requests
    assert first["tool_choice"] == "required"
    assert first["tools"][-1] == "give_verdict"
    assert "evaluate whether the answer is exactly right" in (
        first["messages"][0]["content"]
    )
    tool_reply = second["messages"][-1]
    assert tool_reply["role"] == "tool"
    assert tool_reply["tool_call_id"] == "call-1-0"
    assert json.loads(tool_reply["content"])["actual_output"] == "4"

    tools = [(s.get("tool"), s["status"]) for s in metric.steps]
    assert tools == [
        ("read_test_case", "done"),
        ("run_evaluator", "done"),
        (None, "done"),
    ]
    assert json.loads(metric.steps[1]["result"])["score"] == 1.0
    assert metric.steps[-1]["verdict"] == 1.0


def test_native_last_turn_offers_and_requires_only_the_verdict():
    metric, model = native_judge(
        [[use("read_test_case")], [give(0.4)]], max_steps=2
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.4
    last = model.requests[-1]
    assert last["tools"] == ["give_verdict"]
    assert last["tool_choice"] == {
        "type": "function",
        "function": {"name": "give_verdict"},
    }


def test_native_run_without_a_verdict_fails_and_keeps_its_steps():
    metric, _ = native_judge(
        [[use("read_test_case")], [use("read_test_case")]], max_steps=2
    )
    with pytest.raises(DeepEvalError, match="no verdict within max_steps=2"):
        metric.measure(SINGLE, _show_indicator=False)
    assert [s["tool"] for s in metric.steps] == ["read_test_case"]


def test_native_mistakes_go_back_to_the_agent():
    metric, model = native_judge(
        [
            [("give_verdict", "{bad")],
            "I think it is fine.",
            [use("no_such_tool")],
            [give(0.5)],
        ]
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.5

    bad_verdict = model.requests[1]["messages"][-1]
    assert bad_verdict["role"] == "tool"
    assert "give_verdict needs a numeric score" in bad_verdict["content"]
    nudge = model.requests[2]["messages"][-1]
    assert nudge == {
        "role": "user",
        "content": "Call one of your tools, or give your verdict with give_verdict.",
    }
    unknown = metric.steps[0]
    assert unknown["status"] == "failed"
    assert "Unknown tool" in json.loads(unknown["result"])["error"]


def test_a_native_rubric_verdict_names_a_band_and_scores_inside_it():
    metric, model = native_judge(
        [[give(0.97)], [give_band("0 to 0.4", 0.97)]], rubric=RUBRIC
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.4
    refused = model.requests[1]["messages"][-1]
    assert "one of: '0 to 0.4', '0.5 to 1'" in refused["content"]
    assert metric.steps[-1]["band"] == "0 to 0.4"
    assert metric._verdict_tool_schema()["function"]["parameters"][
        "properties"
    ]["band"]["enum"] == ["0 to 0.4", "0.5 to 1"]


@pytest.mark.parametrize("async_mode", [False, True])
def test_rejected_tools_fall_back_to_the_json_loop(async_mode):
    metric, model = native_judge(
        [],
        model_kwargs={
            "replies": [call("read_test_case"), verdict(0.6, "json")],
            "reject": True,
        },
        async_mode=async_mode,
    )
    assert metric.measure(SINGLE, _show_indicator=False) == 0.6
    assert metric.reason == "json"
    assert len(model.requests) == 1
    assert len(model.prompts) == 2
    assert "Tool calls: JSON" in metric.verbose_logs


def test_native_cost_accrues_per_turn():
    metric, _ = native_judge([[use("read_test_case")], [give(1.0)]])
    metric.using_native_model = True
    metric.measure(SINGLE, _show_indicator=False)
    assert metric.evaluation_cost == pytest.approx(0.02)


def _json_loop(on_step):
    return judge([call("read_test_case"), verdict(1.0)], on_step=on_step)


def _native_loop(on_step):
    return native_judge([[use("read_test_case")], [give(1.0)]], on_step=on_step)


@pytest.mark.parametrize("build", [_json_loop, _native_loop])
def test_on_step_follows_the_run(build):
    seen = []
    metric, _ = build(seen.append)
    metric.measure(SINGLE, _show_indicator=False)

    assert [[s["status"] for s in steps] for steps in seen] == [
        ["running"],
        ["done"],
        ["done", "done"],
    ]
    assert seen[0][0]["tool"] == "read_test_case"
    assert "result" not in seen[0][0]
    assert seen[-1][-1]["verdict"] == 1.0
    # Each call gets its own copy.
    assert seen[0][0] is not seen[1][0]


def test_a_failing_on_step_does_not_break_the_run():
    def explode(_):
        raise RuntimeError("listener down")

    metric, _ = _native_loop(explode)
    assert metric.measure(SINGLE, _show_indicator=False) == 1.0


def test_default_decision_models_can_be_turned_off(monkeypatch):
    import deepeval.metrics.agent_judge.agent_judge as module

    monkeypatch.setattr(
        module,
        "initialize_system_one_model",
        lambda model, mode: FakeSystemOneModel(),
    )
    with_default = AgentJudge(name="x", prompt="p", model=CannedLLM())
    assert with_default.decision_model is not None

    without = AgentJudge(
        name="x",
        prompt="p",
        model=CannedLLM(),
        use_default_decision_models=False,
    )
    assert without.decision_model is None
    assert without.audio_decision_model is None
    assert "jev_eval" not in without.available_evaluators
