"""Export evaluation results as a JUnit XML report.

CI systems (GitHub Actions test reporters, GitLab merge request test reports,
Jenkins, Azure Pipelines, CircleCI, ...) understand JUnit XML. This module
turns a list of ``TestResult`` objects into that format:

- the evaluation run becomes ``<testsuites>``,
- each test case becomes a ``<testsuite>``,
- each metric (or classifier) on a test case becomes a ``<testcase>``.

A metric that fails gives a ``<failure>``, and a metric that errored gives an
``<error>``. A metric that gives a score but no pass/fail verdict (for example
``threshold=None``) gives a ``<skipped>``, so that it does not count as a pass.
The score, threshold and judge details are kept as ``<properties>`` so that CI
tools can show them next to the result.

CI tools identify an entry by its ``classname`` and ``name``, so repeated names
get a suffix: ``test_capital``, ``test_capital (2)``.
"""

import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from deepeval.evaluate.types import TestResult
from deepeval.test_run.api import Classification, MetricData

# XML 1.0 allows only these characters. LLM output sometimes contains control
# characters, and one of them is enough to make the whole report unreadable.
_ILLEGAL_XML_CHARS = re.compile(
    "[^\u0009\u000a\u000d -퟿-�\U00010000-\U0010ffff]"
)

# Inputs and outputs are added to failure details to help debugging in CI.
# They are cut to this length so that a long document does not bloat the
# report.
_MAX_FIELD_CHARS = 2000

_DEFAULT_SUITE_NAME = "deepeval"

_NO_VERDICT_MESSAGE = "No pass/fail verdict"


def _clean(value: object) -> str:
    return _ILLEGAL_XML_CHARS.sub("", str(value))


def _unique_name(value: object, used: Set[str]) -> str:
    """Return ``value`` as a name that is not in ``used`` yet, and add it."""
    base = _clean(value)
    name = base
    number = 2
    while name in used:
        name = f"{base} ({number})"
        number += 1
    used.add(name)
    return name


def _truncate(value: str, limit: int = _MAX_FIELD_CHARS) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"... [{len(value) - limit} more characters]"


def _format_number(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def _stringify_field(value: object) -> str:
    """Turn an input or output field into text. Multimodal fields are lists
    of strings and images; images are shown by their ``repr``."""
    if isinstance(value, (list, tuple)):
        return " ".join(str(part) for part in value)
    return str(value)


def _test_case_details(test_result: TestResult) -> str:
    """A short text view of the test case, added below each failure."""
    lines: List[str] = []
    if test_result.conversational:
        for turn in test_result.turns or []:
            lines.append(
                f"{turn.role}: {_truncate(_stringify_field(turn.content))}"
            )
    else:
        fields = (
            ("Input", test_result.input),
            ("Actual output", test_result.actual_output),
            ("Expected output", test_result.expected_output),
        )
        for label, value in fields:
            if value is not None:
                lines.append(f"{label}: {_truncate(_stringify_field(value))}")
    return "\n".join(lines)


def _add_properties(
    element: ET.Element, properties: Sequence[Tuple[str, object]]
) -> None:
    present = [(name, value) for name, value in properties if value is not None]
    if not present:
        return
    properties_element = ET.SubElement(element, "properties")
    for name, value in present:
        if isinstance(value, bool):
            value = str(value).lower()
        ET.SubElement(
            properties_element,
            "property",
            {"name": name, "value": _clean(value)},
        )


def _add_outcome(
    testcase: ET.Element,
    tag: str,
    message: str,
    outcome_type: str,
    body: str,
) -> None:
    outcome = ET.SubElement(
        testcase,
        tag,
        {"message": _clean(message), "type": outcome_type},
    )
    outcome.text = _clean(body)


def _add_no_verdict(testcase: ET.Element, counts: Dict[str, int]) -> None:
    counts["skipped"] += 1
    ET.SubElement(testcase, "skipped", {"message": _NO_VERDICT_MESSAGE})


def _join_body(*parts: Optional[str]) -> str:
    return "\n\n".join(part for part in parts if part)


def _metric_testcase(
    suite: ET.Element,
    classname: str,
    metric: MetricData,
    details: str,
    counts: Dict[str, int],
    used_names: Set[str],
) -> None:
    testcase = ET.SubElement(
        suite,
        "testcase",
        {
            "classname": classname,
            "name": _unique_name(metric.name, used_names),
            "time": "0",
        },
    )
    _add_properties(
        testcase,
        [
            ("score", metric.score),
            ("threshold", metric.threshold),
            ("success", metric.success),
            ("strict_mode", metric.strict_mode),
            ("flaky", metric.flaky or None),
            ("evaluation_model", metric.evaluation_model),
            ("evaluation_cost", metric.evaluation_cost),
        ],
    )
    counts["tests"] += 1

    # An exception can have an empty message, so do not test for truthiness.
    if metric.error is not None:
        counts["errors"] += 1
        _add_outcome(
            testcase,
            "error",
            message=f"{metric.name} errored: {metric.error}",
            outcome_type="MetricError",
            body=_join_body(metric.error, details),
        )
    elif metric.success is False:
        counts["failures"] += 1
        _add_outcome(
            testcase,
            "failure",
            message=(
                f"{metric.name} failed: score "
                f"{_format_number(metric.score)} "
                f"(threshold {_format_number(metric.threshold)})"
            ),
            outcome_type="MetricFailure",
            body=_join_body(
                f"Reason: {metric.reason}" if metric.reason else None,
                details,
            ),
        )
    elif metric.success is None:
        _add_no_verdict(testcase, counts)


def _format_label(label: Union[str, List[str], None]) -> str:
    if label is None:
        return "N/A"
    if isinstance(label, list):
        return " | ".join(label)
    return label


def _classification_testcase(
    suite: ET.Element,
    classname: str,
    classification: Classification,
    details: str,
    counts: Dict[str, int],
    used_names: Set[str],
) -> None:
    testcase = ET.SubElement(
        suite,
        "testcase",
        {
            "classname": classname,
            "name": _unique_name(classification.name, used_names),
            "time": "0",
        },
    )
    expected = classification.expected_label
    _add_properties(
        testcase,
        [
            ("label", classification.label),
            (
                "expected_label",
                _format_label(expected) if expected is not None else None,
            ),
            ("success", classification.success),
            ("confidence", classification.confidence),
            ("evaluation_model", classification.evaluation_model),
            ("evaluation_cost", classification.evaluation_cost),
        ],
    )
    counts["tests"] += 1

    if classification.error is not None:
        counts["errors"] += 1
        _add_outcome(
            testcase,
            "error",
            message=f"{classification.name} errored: {classification.error}",
            outcome_type="ClassifierError",
            body=_join_body(classification.error, details),
        )
    elif classification.success is False:
        counts["failures"] += 1
        _add_outcome(
            testcase,
            "failure",
            message=(
                f"{classification.name} failed: label "
                f"{_format_label(classification.label)} "
                f"(expected {_format_label(expected)})"
            ),
            outcome_type="ClassifierFailure",
            body=_join_body(
                (
                    f"Reason: {classification.reason}"
                    if classification.reason
                    else None
                ),
                details,
            ),
        )
    elif classification.success is None:
        _add_no_verdict(testcase, counts)


def _test_case_testcase(
    suite: ET.Element,
    classname: str,
    test_result: TestResult,
    details: str,
    counts: Dict[str, int],
) -> None:
    """A test case without metrics or classifiers still gets one entry, so
    that it is not missing from the report."""
    testcase = ET.SubElement(
        suite,
        "testcase",
        {"classname": classname, "name": classname, "time": "0"},
    )
    counts["tests"] += 1
    if test_result.success is False:
        counts["failures"] += 1
        _add_outcome(
            testcase,
            "failure",
            message=f"{test_result.name} failed",
            outcome_type="TestCaseFailure",
            body=details,
        )
    elif test_result.success is None:
        _add_no_verdict(testcase, counts)


def build_junit_xml(
    test_results: List[TestResult],
    suite_name: Optional[str] = None,
    run_duration: Optional[float] = None,
) -> ET.Element:
    """Build the JUnit XML tree for ``test_results``.

    Returns the ``<testsuites>`` root element. Use ``export_junit_xml`` to
    write the report to a file.
    """
    suite_name = suite_name or _DEFAULT_SUITE_NAME
    root = ET.Element("testsuites", {"name": _clean(suite_name)})
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    used_classnames: Set[str] = set()

    for index, test_result in enumerate(test_results):
        classname = _unique_name(
            test_result.name or f"test_case_{index}", used_classnames
        )
        used_names: Set[str] = set()
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        suite = ET.SubElement(root, "testsuite", {"name": classname})
        _add_properties(
            suite,
            [
                ("conversational", test_result.conversational),
                ("multimodal", test_result.multimodal),
                ("success", test_result.success),
            ],
        )

        details = _test_case_details(test_result)
        metrics_data = test_result.metrics_data or []
        classifications = test_result.classifications or []

        for metric in metrics_data:
            _metric_testcase(
                suite, classname, metric, details, counts, used_names
            )
        for classification in classifications:
            _classification_testcase(
                suite, classname, classification, details, counts, used_names
            )
        if not metrics_data and not classifications:
            _test_case_testcase(suite, classname, test_result, details, counts)

        suite.set("tests", str(counts["tests"]))
        suite.set("failures", str(counts["failures"]))
        suite.set("errors", str(counts["errors"]))
        suite.set("skipped", str(counts["skipped"]))
        suite.set("time", "0")
        for key in totals:
            totals[key] += counts[key]

    root.set("tests", str(totals["tests"]))
    root.set("failures", str(totals["failures"]))
    root.set("errors", str(totals["errors"]))
    root.set("skipped", str(totals["skipped"]))
    root.set("time", f"{run_duration:.3f}" if run_duration else "0")
    return root


def to_junit_xml_string(
    test_results: List[TestResult],
    suite_name: Optional[str] = None,
    run_duration: Optional[float] = None,
) -> str:
    """Return the JUnit XML report for ``test_results`` as a string."""
    root = build_junit_xml(test_results, suite_name, run_duration)
    ET.indent(root)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        root, encoding="unicode"
    )


def export_junit_xml(
    test_results: List[TestResult],
    path: str,
    suite_name: Optional[str] = None,
    run_duration: Optional[float] = None,
) -> str:
    """Write ``test_results`` as a JUnit XML report to ``path``.

    Parent directories are created when needed. Returns the path of the
    written file.

    Example:
        >>> from deepeval import evaluate
        >>> from deepeval.evaluate import export_junit_xml
        >>> result = evaluate(test_cases=test_cases, metrics=metrics)
        >>> export_junit_xml(result.test_results, "reports/deepeval.xml")
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(to_junit_xml_string(test_results, suite_name, run_duration))
    return path
