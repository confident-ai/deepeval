import os
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from deepeval import evaluate
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import (
    AsyncConfig,
    CacheConfig,
    DisplayConfig,
    export_junit_xml,
)
from deepeval.evaluate.junit import build_junit_xml, to_junit_xml_string
from deepeval.evaluate.types import TestResult as EvalTestResult
from deepeval.metrics import ExactMatchMetric, PatternMatchMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_run.api import Classification, MetricData, TurnApi
from deepeval.tracing import observe, update_current_trace


def _metric(name, success=True, score=1.0, threshold=0.5, **kwargs):
    return MetricData(
        name=name,
        score=score,
        threshold=threshold,
        success=success,
        strictMode=False,
        **kwargs,
    )


def _result(name, metrics_data=None, success=True, **kwargs):
    kwargs.setdefault("conversational", False)
    return EvalTestResult(
        name=name,
        success=success,
        metrics_data=metrics_data,
        **kwargs,
    )


def _testcases(root: ET.Element):
    return {
        (tc.get("classname"), tc.get("name")): tc
        for tc in root.iter("testcase")
    }


def _properties(testcase: ET.Element):
    return {
        p.get("name"): p.get("value")
        for p in testcase.findall("properties/property")
    }


def test_one_testcase_per_metric_with_pass_fail_and_error():
    results = [
        _result(
            "refund_question",
            input="Can I get a refund?",
            actual_output="No.",
            expected_output="Yes, within 30 days.",
            success=False,
            metrics_data=[
                _metric(
                    "Answer Relevancy",
                    evaluationModel="gpt-4.1",
                    evaluationCost=0.0012,
                ),
                _metric(
                    "Correctness [GEval]",
                    success=False,
                    score=0.25,
                    threshold=0.7,
                    reason="The answer contradicts the refund policy.",
                ),
                _metric(
                    "Faithfulness",
                    success=None,
                    score=None,
                    error="Rate limit exceeded",
                ),
            ],
        ),
        _result("greeting", metrics_data=[_metric("Answer Relevancy")]),
    ]

    root = build_junit_xml(results, suite_name="nightly", run_duration=12.5)

    assert root.tag == "testsuites"
    assert root.get("name") == "nightly"
    assert root.get("tests") == "4"
    assert root.get("failures") == "1"
    assert root.get("errors") == "1"
    assert root.get("time") == "12.500"

    suites = root.findall("testsuite")
    assert [s.get("name") for s in suites] == ["refund_question", "greeting"]
    assert suites[0].get("tests") == "3"
    assert suites[0].get("failures") == "1"
    assert suites[0].get("errors") == "1"
    assert suites[1].get("failures") == "0"

    testcases = _testcases(root)

    passed = testcases[("refund_question", "Answer Relevancy")]
    assert passed.find("failure") is None and passed.find("error") is None
    props = _properties(passed)
    assert props["score"] == "1.0"
    assert props["threshold"] == "0.5"
    assert props["success"] == "true"
    assert props["evaluation_model"] == "gpt-4.1"
    assert props["evaluation_cost"] == "0.0012"

    failure = testcases[("refund_question", "Correctness [GEval]")].find(
        "failure"
    )
    assert failure is not None
    assert failure.get("type") == "MetricFailure"
    assert failure.get("message") == (
        "Correctness [GEval] failed: score 0.25 (threshold 0.70)"
    )
    assert "contradicts the refund policy" in failure.text
    # The test case is included so the failure can be debugged in CI.
    assert "Input: Can I get a refund?" in failure.text
    assert "Actual output: No." in failure.text
    assert "Expected output: Yes, within 30 days." in failure.text

    error = testcases[("refund_question", "Faithfulness")].find("error")
    assert error is not None
    assert error.get("type") == "MetricError"
    assert "Rate limit exceeded" in error.get("message")


def test_rows_without_verdict_are_skipped():
    root = build_junit_xml(
        [
            _result(
                "no_threshold",
                success=None,
                metrics_data=[
                    _metric("Custom", success=None, score=0.4, threshold=None),
                    _metric("Decided"),
                ],
                classifications=[
                    Classification(name="Topic", label="billing", success=None)
                ],
            ),
            _result("no_metrics", success=None),
            _result("decided", metrics_data=[_metric("Decided")]),
        ]
    )
    testcases = _testcases(root)

    for key in (
        ("no_threshold", "Custom"),
        ("no_threshold", "Topic"),
        ("no_metrics", "no_metrics"),
    ):
        testcase = testcases[key]
        assert testcase.find("failure") is None
        assert testcase.find("error") is None
        assert testcase.find("skipped").get("message") == "No pass/fail verdict"
        assert "success" not in _properties(testcase)
    assert _properties(testcases[("no_threshold", "Custom")])["score"] == "0.4"
    assert (
        _properties(testcases[("no_threshold", "Topic")])["label"] == "billing"
    )
    assert testcases[("no_threshold", "Decided")].find("skipped") is None

    assert [
        (s.get("tests"), s.get("skipped")) for s in root.findall("testsuite")
    ] == [("3", "2"), ("1", "1"), ("1", "0")]
    assert root.get("tests") == "5"
    assert root.get("skipped") == "3"
    assert root.get("failures") == "0"
    assert root.get("errors") == "0"


def test_error_with_empty_message_is_still_an_error():
    root = build_junit_xml(
        [
            _result(
                "empty_error",
                success=False,
                metrics_data=[
                    _metric("Undecided", success=None, score=None, error=""),
                    _metric("Failed", success=False, score=None, error=""),
                ],
                classifications=[Classification(name="Tone", error="")],
            )
        ]
    )
    for testcase in root.iter("testcase"):
        assert testcase.find("error") is not None
        assert testcase.find("failure") is None
        assert testcase.find("skipped") is None
    assert root.get("errors") == "3"
    assert root.get("failures") == "0"
    assert root.get("skipped") == "0"


def test_classifiers_become_testcases():
    results = [
        _result(
            "ticket_42",
            metrics_data=None,
            success=False,
            classifications=[
                Classification(
                    name="Intent",
                    label="billing",
                    expected_label=["refund", "cancellation"],
                    success=False,
                    reason="The user asks for money back.",
                    confidence=0.8,
                ),
                Classification(name="Language", label="en", success=True),
                Classification(name="Tone", error="Model timed out"),
            ],
        )
    ]

    root = build_junit_xml(results)
    testcases = _testcases(root)

    failure = testcases[("ticket_42", "Intent")].find("failure")
    assert failure.get("type") == "ClassifierFailure"
    assert failure.get("message") == (
        "Intent failed: label billing (expected refund | cancellation)"
    )
    assert "money back" in failure.text
    props = _properties(testcases[("ticket_42", "Intent")])
    assert props["label"] == "billing"
    assert props["expected_label"] == "refund | cancellation"
    assert props["confidence"] == "0.8"

    assert testcases[("ticket_42", "Language")].find("failure") is None
    assert (
        testcases[("ticket_42", "Tone")].find("error").get("type")
        == "ClassifierError"
    )
    assert root.get("tests") == "3"
    assert root.get("failures") == "1"
    assert root.get("errors") == "1"


def test_repeated_names_get_distinct_identifiers():
    # Two pytest files can contain the same test function, a metric can run
    # twice on a test case, and a multi-label classifier gives one
    # classification per label.
    labels = [
        Classification(name="Topic", label=label, success=None)
        for label in ("billing", "refund")
    ]
    results = [
        _result(
            "test_capital",
            metrics_data=[_metric("Correctness"), _metric("Correctness")],
            classifications=labels,
        ),
        _result("test_capital", metrics_data=[_metric("Correctness")]),
        _result("test_capital (2)", metrics_data=[_metric("Correctness")]),
        _result("test_capital"),
    ]

    root = build_junit_xml(results)

    assert [s.get("name") for s in root.findall("testsuite")] == [
        "test_capital",
        "test_capital (2)",
        "test_capital (2) (2)",
        "test_capital (3)",
    ]
    assert [
        (tc.get("classname"), tc.get("name")) for tc in root.iter("testcase")
    ] == [
        ("test_capital", "Correctness"),
        ("test_capital", "Correctness (2)"),
        ("test_capital", "Topic"),
        ("test_capital", "Topic (2)"),
        ("test_capital (2)", "Correctness"),
        ("test_capital (2) (2)", "Correctness"),
        ("test_capital (3)", "test_capital (3)"),
    ]


def test_test_case_without_metrics_keeps_its_verdict():
    root = build_junit_xml(
        [
            _result("skipped_metrics", metrics_data=None, success=False),
            _result("fine", metrics_data=[], success=True),
        ]
    )
    testcases = _testcases(root)
    assert (
        testcases[("skipped_metrics", "skipped_metrics")]
        .find("failure")
        .get("type")
        == "TestCaseFailure"
    )
    assert testcases[("fine", "fine")].find("failure") is None
    assert root.get("tests") == "2"


def test_conversational_turns_are_in_failure_details():
    root = build_junit_xml(
        [
            _result(
                "support_chat",
                conversational=True,
                success=False,
                turns=[
                    TurnApi(role="user", content="My order is late.", order=0),
                    TurnApi(role="assistant", content="Too bad.", order=1),
                ],
                metrics_data=[
                    _metric("Role Adherence", success=False, score=0.1)
                ],
            )
        ]
    )
    failure = next(root.iter("failure"))
    assert "user: My order is late." in failure.text
    assert "assistant: Too bad." in failure.text
    suite = root.find("testsuite")
    assert _properties(suite)["conversational"] == "true"


def test_illegal_xml_characters_are_removed_and_report_parses():
    results = [
        _result(
            "control\x00chars",
            input="bad \x01 input ￾",
            actual_output="out\x1b[31m",
            success=False,
            metrics_data=[
                _metric(
                    "Metric\x07",
                    success=False,
                    score=0.0,
                    reason="reason with \x0b vertical tab & <tags>",
                )
            ],
        )
    ]
    xml = to_junit_xml_string(results)
    root = ET.fromstring(xml.encode("utf-8"))
    testcase = next(root.iter("testcase"))
    assert testcase.get("classname") == "controlchars"
    assert testcase.get("name") == "Metric"
    failure = testcase.find("failure")
    assert "reason with  vertical tab & <tags>" in failure.text
    assert "bad  input " in failure.text


def test_long_fields_are_truncated():
    root = build_junit_xml(
        [
            _result(
                "long",
                input="x" * 5000,
                success=False,
                metrics_data=[_metric("M", success=False, score=0.0)],
            )
        ]
    )
    failure = next(root.iter("failure"))
    assert "x" * 2000 + "... [3000 more characters]" in failure.text
    assert "x" * 2001 not in failure.text


def test_multimodal_input_is_stringified():
    root = build_junit_xml(
        [
            _result(
                "mm",
                multimodal=True,
                input=["Describe", "the image"],
                success=False,
                metrics_data=[_metric("M", success=False, score=0.0)],
            )
        ]
    )
    assert "Input: Describe the image" in next(root.iter("failure")).text


def test_export_junit_xml_creates_parent_dirs(tmp_path: Path):
    path = tmp_path / "reports" / "nested" / "deepeval.xml"
    written = export_junit_xml(
        [_result("demo", metrics_data=[_metric("M")])], str(path)
    )
    assert written == str(path)
    content = path.read_text(encoding="utf-8")
    assert content.startswith('<?xml version="1.0" encoding="utf-8"?>')
    root = ET.parse(path).getroot()
    assert root.get("name") == "deepeval"
    assert root.get("tests") == "1"


def _run_evaluate(display_config: DisplayConfig, run_async: bool = False):
    evaluate(
        test_cases=[
            LLMTestCase(
                input="Capital of France?",
                actual_output="Paris",
                expected_output="Paris",
            ),
            LLMTestCase(
                input="Capital of Italy?",
                actual_output="Milan",
                expected_output="Rome",
            ),
        ],
        metrics=[ExactMatchMetric()],
        async_config=AsyncConfig(run_async=run_async),
        display_config=display_config,
    )


def _run_evals_iterator(display_config: DisplayConfig):
    @observe()
    def app(value, output, expected):
        update_current_trace(
            input=value, output=output, expected_output=expected
        )
        return output

    dataset = EvaluationDataset(
        goldens=[
            Golden(input="Capital of France?", expected_output="Paris"),
            Golden(input="Capital of Italy?", expected_output="Rome"),
        ]
    )
    outputs = {"Capital of France?": "Paris", "Capital of Italy?": "Milan"}
    for golden in dataset.evals_iterator(
        metrics=[ExactMatchMetric()],
        display_config=display_config,
        cache_config=CacheConfig(write_cache=False, use_cache=False),
    ):
        app(golden.input, outputs[golden.input], golden.expected_output)


@pytest.mark.parametrize(
    "run",
    [
        _run_evaluate,
        lambda config: _run_evaluate(config, run_async=True),
        _run_evals_iterator,
    ],
    ids=["evaluate", "evaluate-async", "evals_iterator"],
)
def test_display_config_writes_junit_report(tmp_path: Path, run):
    path = tmp_path / "out" / "junit.xml"
    run(
        DisplayConfig(
            print_results=False,
            show_indicator=False,
            junit_xml_path=str(path),
        )
    )

    root = ET.parse(path).getroot()
    assert root.get("tests") == "2"
    assert root.get("failures") == "1"
    assert root.get("errors") == "0"
    failures = list(root.iter("failure"))
    assert len(failures) == 1
    assert "Actual output: Milan" in failures[0].text
    assert "Expected output: Rome" in failures[0].text


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
def test_evaluate_reports_scores_without_threshold_as_skipped(
    tmp_path: Path, run_async
):
    path = tmp_path / "junit.xml"
    evaluate(
        test_cases=[
            LLMTestCase(
                input="2+2?", actual_output="five", expected_output="4"
            ),
            LLMTestCase(input="2+3?", actual_output="5", expected_output="5"),
        ],
        metrics=[
            ExactMatchMetric(),
            PatternMatchMetric(pattern="[0-9]+", threshold=None),
        ],
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(
            print_results=False,
            show_indicator=False,
            junit_xml_path=str(path),
        ),
    )

    root = ET.parse(path).getroot()
    assert root.get("tests") == "4"
    assert root.get("failures") == "1"
    assert root.get("errors") == "0"
    assert root.get("skipped") == "2"
    assert [s.get("skipped") for s in root.findall("testsuite")] == ["1", "1"]


def test_cli_test_run_writes_junit_report(tmp_path: Path):
    test_file = tmp_path / "test_capitals.py"
    test_file.write_text(
        textwrap.dedent(
            """
            import pytest
            from deepeval import assert_test
            from deepeval.metrics import ExactMatchMetric
            from deepeval.test_case import LLMTestCase

            @pytest.mark.parametrize(
                "output,expected",
                [("Paris", "Paris"), ("Milan", "Rome")],
            )
            def test_capital(output, expected):
                assert_test(
                    LLMTestCase(
                        input="Capital?",
                        actual_output=output,
                        expected_output=expected,
                    ),
                    [ExactMatchMetric()],
                )
            """
        )
    )
    report = tmp_path / "reports" / "deepeval.xml"
    env = {
        **os.environ,
        "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
        "DEEPEVAL_NO_INSPECT_PROMPT": "1",
    }
    env.pop("CONFIDENT_API_KEY", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from deepeval.cli.main import app; app()",
            "test",
            "run",
            str(test_file),
            "--identifier",
            "capitals",
            "--junit-report",
            str(report),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    # One of the two test cases fails, so pytest exits with code 1.
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "JUnit XML report saved to" in completed.stdout

    root = ET.parse(report).getroot()
    assert root.get("name") == "capitals"
    assert root.get("tests") == "2"
    assert root.get("failures") == "1"
    assert float(root.get("time")) > 0
    failure = next(root.iter("failure"))
    assert failure.get("message").startswith("Exact Match failed")
    assert "Actual output: Milan" in failure.text


def test_cli_exports_component_failure_with_passing_main_metric(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from deepeval.cli.test.command import _export_junit_report
    from deepeval.test_run import global_test_run_manager
    from deepeval.test_run.api import LLMApiTestCase
    from deepeval.tracing.api import BaseApiSpan, TraceApi

    span = BaseApiSpan(
        uuid="span",
        name="retrieve",
        type="base",
        status="SUCCESS",
        startTime="0",
        endTime="1",
        metricsData=[_metric("relevance", success=False, score=0)],
    )
    case = LLMApiTestCase(
        name="answer",
        input="question",
        success=False,
        metricsData=[_metric("accuracy")],
        trace=TraceApi(
            uuid="trace", startTime="0", endTime="1", baseSpans=[span]
        ),
    )
    run = SimpleNamespace(test_cases=[case], conversational_test_cases=[])
    monkeypatch.setattr(global_test_run_manager, "test_run", run)
    path = tmp_path / "report.xml"
    _export_junit_report(str(path), None, 1.0)
    root = ET.parse(path).getroot()
    assert root.get("tests") == "2"
    assert root.get("failures") == "1"
    assert (
        _testcases(root)[("retrieve", "relevance")].find("failure") is not None
    )
