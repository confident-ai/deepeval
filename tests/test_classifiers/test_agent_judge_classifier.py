"""AgentJudgeClassifier: the AgentJudge agent loop and tools, ending in a label
instead of a score. Driven by the same scripted models as AgentJudge's tests."""

import json

import pytest

from deepeval.classifiers import AgentJudgeClassifier, Label
from deepeval.errors import DeepEvalError
from deepeval.semantic_layer.evaluator import EvaluatorTarget
from deepeval.test_case import ConversationalTestCase, LLMTestCase, Turn
from tests.test_metrics.system_one_fakes import ScriptedLLM
from tests.test_metrics.test_agent_judge_metric import (
    SINGLE,
    ToolScriptedLLM,
    _steps,
    call,
    use,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("DEEPEVAL_MODE", "DEEPEVAL_EVAL_MODE", "TYPESAFE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DEEPEVAL_DISABLE_LEGACY_KEYFILE", "1")
    yield


LABELS = [
    Label("Right", "The answer matches the expected output exactly."),
    Label("Wrong", "The answer does not match the expected output."),
]


def label(name, reason="because"):
    return json.dumps(
        {"thought": "done", "tool": None, "label": name, "reason": reason}
    )


def give_label(name, reason="because"):
    return "give_verdict", json.dumps({"label": name, "reason": reason})


def classifier(replies, **kwargs):
    model = ScriptedLLM(replies)
    return (
        AgentJudgeClassifier(
            name="Answer",
            prompt="label whether the answer is exactly right",
            labels=LABELS,
            model=model,
            **kwargs,
        ),
        model,
    )


def native_classifier(turns, **kwargs):
    model = ToolScriptedLLM(turns, **kwargs.pop("model_kwargs", {}))
    return (
        AgentJudgeClassifier(
            name="Answer",
            prompt="label whether the answer is exactly right",
            labels=LABELS,
            model=model,
            **kwargs,
        ),
        model,
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_json_run_investigates_then_labels(async_mode):
    clf, model = classifier(
        [
            call("read_test_case"),
            call("run_evaluator", name="exact_match"),
            label("Right", "exact_match matched."),
        ],
        async_mode=async_mode,
    )

    assert clf.classify(SINGLE, _show_indicator=False) == "Right"
    assert (clf.label, clf.reason, clf.error) == (
        "Right",
        "exact_match matched.",
        None,
    )
    assert [c.label for c in clf.classifications] == ["Right"]
    assert [s.get("tool") for s in clf.steps] == [
        "read_test_case",
        "run_evaluator",
        None,
    ]
    assert clf.steps[-1] == {
        "thought": "done",
        "label": "Right",
        "status": "done",
    }
    assert json.loads(_steps(model)[1]["result"])["score"] == 1.0

    prompt = model.prompts[0]
    assert "- Right: The answer matches the expected output exactly." in prompt
    assert "If none of them fits" not in prompt
    assert '"label": one of the labels above' in prompt
    assert "3. label Right" in clf.verbose_logs


def test_label_names_match_case_insensitively():
    clf, _ = classifier([label("wrong")])
    assert clf.classify(SINGLE, _show_indicator=False) == "Wrong"


def test_an_unknown_label_goes_back_to_the_agent():
    clf, model = classifier([label("Maybe"), label("Wrong")])
    assert clf.classify(SINGLE, _show_indicator=False) == "Wrong"
    error = json.loads(_steps(model)[0]["result"])["error"]
    assert error == (
        "'Maybe' is not one of the labels. Give one of: 'Right', 'Wrong'."
    )


def test_a_forced_unknown_label_is_an_error_not_a_guess():
    clf, _ = classifier([label("Maybe")], max_steps=1)
    assert clf.classify(SINGLE, _show_indicator=False) is None
    assert "'Maybe' is not one of the labels" in clf.error
    assert clf.classifications == []
    assert clf.steps[-1]["status"] == "failed"


def test_none_is_offered_only_when_allowed():
    clf, model = classifier([label("NONE")], allow_none=True)
    assert clf.classify(SINGLE, _show_indicator=False) is None
    assert clf.error is None
    assert "If none of them fits, give the label NONE." in model.prompts[0]

    strict, _ = classifier([label("NONE"), label("Right")])
    assert strict.classify(SINGLE, _show_indicator=False) == "Right"


def test_last_step_must_give_a_label():
    clf, model = classifier([call("read_test_case")], max_steps=2)
    with pytest.raises(DeepEvalError, match="no verdict within max_steps=2"):
        clf.classify(SINGLE, _show_indicator=False)
    assert "Give your label now" in model.prompts[-1]
    assert [s["tool"] for s in clf.steps] == ["read_test_case"]


def test_a_recorded_mismatch_does_not_block_a_label_but_is_named_at_the_end():
    clf, model = classifier(
        [
            call(
                "cross_check",
                claim="refund amount",
                stated="$154.44",
                found="$163.44",
                matches=False,
            ),
            label("Right"),
        ],
        max_steps=2,
    )
    assert clf.classify(SINGLE, _show_indicator=False) == "Right"
    assert "did not match: refund amount" in model.prompts[-1]
    assert "Your label must agree with the checks" in model.prompts[0]
    assert "A passing verdict cannot follow" not in model.prompts[0]


@pytest.mark.parametrize("async_mode", [False, True])
def test_native_run_labels_through_give_verdict(async_mode):
    seen = []
    clf, model = native_classifier(
        [
            [use("read_test_case")],
            [give_label("Maybe")],
            [give_label("Wrong", "4 is right but I disagree.")],
        ],
        async_mode=async_mode,
        allow_none=True,
        on_step=seen.append,
    )
    assert clf.classify(SINGLE, _show_indicator=False) == "Wrong"
    assert model.prompts == []

    verdict_tool = clf._judge._verdict_tool_schema()["function"]
    assert verdict_tool["parameters"]["properties"]["label"]["enum"] == [
        "Right",
        "Wrong",
        "NONE",
    ]
    refused = model.requests[2]["messages"][-1]
    assert "'Maybe' is not one of the labels" in refused["content"]
    assert seen[-1][-1]["label"] == "Wrong"
    assert "Tool calls: native" in clf.verbose_logs


def test_native_last_turn_requires_a_label():
    clf, model = native_classifier(
        [[use("read_test_case")], [use("read_test_case")]], max_steps=2
    )
    with pytest.raises(DeepEvalError, match="no verdict"):
        clf.classify(SINGLE, _show_indicator=False)
    assert model.requests[-1]["tools"] == ["give_verdict"]


def test_native_cost_is_the_classifiers():
    clf, _ = native_classifier([[use("read_test_case")], [give_label("Right")]])
    clf._judge.using_native_model = True
    clf.classify(SINGLE, _show_indicator=False)
    assert clf.evaluation_cost == pytest.approx(0.02)


def test_conversations_and_traces_get_their_own_tools():
    convo = ConversationalTestCase(
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content="hello"),
        ]
    )
    clf, model = classifier([call("read_conversation"), label("Right")])
    clf.classify(convo, _show_indicator=False)
    assert clf._judge.target is EvaluatorTarget.MULTI_TURN
    assert len(json.loads(_steps(model)[0]["result"])) == 2

    traced = LLMTestCase(input="q", actual_output="a")
    traced._trace_dict = {"name": "agent", "type": "agent", "children": []}
    clf, model = classifier([call("list_spans"), label("Right")])
    clf.classify(traced, _show_indicator=False)
    assert clf._judge.target is EvaluatorTarget.TRAJECTORY
    assert "query_span" in model.prompts[0]


def test_copy_rebuilds_the_same_classifier():
    clf, _ = classifier([label("Right")], allow_none=True, max_steps=7)
    clone = clf.copy()
    assert clone is not clf
    assert (clone.prompt, clone.labels, clone.allow_none, clone.max_steps) == (
        clf.prompt,
        clf.labels,
        True,
        7,
    )
    assert clone.description == clf.prompt
    assert clone._judge is not clf._judge


def test_it_is_not_offered_to_agent_judges_as_a_tool():
    clf, _ = classifier([label("Right")])
    names = set(clf._judge.available_evaluators) | set(
        clf._judge.unavailable_evaluators
    )
    assert not any("judge" in name for name in names)


@pytest.mark.parametrize("run_async", [False, True])
def test_evaluate_compares_the_label_with_the_expected_one(
    tmp_path, monkeypatch, run_async
):
    from deepeval import evaluate
    from deepeval.evaluate.configs import AsyncConfig, DisplayConfig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    clf, _ = classifier([label("Wrong", "off by one")])
    result = evaluate(
        test_cases=[
            LLMTestCase(
                input="2+2?",
                actual_output="5",
                expected_labels={"Answer": "Wrong"},
            )
        ],
        classifiers=[clf],
        display_config=DisplayConfig(show_indicator=False, print_results=False),
        async_config=AsyncConfig(run_async=run_async),
    )
    test_result = result.test_results[0]
    (classification,) = test_result.classifications
    assert (classification.label, classification.reason) == (
        "Wrong",
        "off by one",
    )
    assert classification.success is True
    assert test_result.success is True


@pytest.mark.parametrize("run_async", [False, True])
def test_classifier_cache_respects_max_steps(tmp_path, monkeypatch, run_async):
    from deepeval import evaluate
    from deepeval.evaluate.configs import (
        AsyncConfig,
        CacheConfig,
        DisplayConfig,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

    def evaluate_label(clf):
        result = evaluate(
            test_cases=[SINGLE],
            classifiers=[clf],
            display_config=DisplayConfig(
                show_indicator=False, print_results=False
            ),
            async_config=AsyncConfig(run_async=run_async),
            cache_config=CacheConfig(use_cache=True),
        )
        return result.test_results[0].classifications[0].label

    short, _ = classifier([label("Wrong")], max_steps=1)
    assert evaluate_label(short) == "Wrong"

    long, judge = classifier(
        [call("read_test_case"), label("Right")], max_steps=2
    )
    assert evaluate_label(long) == "Right"
    assert len(judge.prompts) == 2

    same_budget, judge = classifier([label("Wrong")], max_steps=2)
    assert evaluate_label(same_budget) == "Right"
    assert not judge.prompts
