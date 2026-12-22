import datetime
import hashlib
import json
import os
import re
from enum import Enum
from typing import TYPE_CHECKING, Any

from deepeval._version import __version__
from deepeval.red_team.red_teamer.cvss import get_severity_from_cvss_score

if TYPE_CHECKING:
    from deepeval.red_team.red_teamer.risk_assessment import RiskAssessment
    from deepeval.red_team.test_case.test_case import RTTestCase


SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tic/sarif-spec/"
    "master/sarif-2.1/schema/sarif-schema-2.1.0.json"
)
SARIF_VERSION = "2.1.0"
DEEPEVAL_INFORMATION_URI = "https://deepeval.com"

_DEFAULT_ARTIFACT_URI = "deepeval_red_team.py"
_DEFAULT_SNIPPET_LIMIT = 500
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _enum_to_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _sanitize_text(text: str | None, max_length: int | None = None) -> str:
    if not text:
        return ""
    cleaned = _CONTROL_CHAR_RE.sub("", str(text)).strip()
    if max_length is not None and len(cleaned) > max_length:
        if max_length <= 3:
            return cleaned[:max_length]
        return cleaned[: max_length - 3].rstrip() + "..."
    return cleaned


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return slug or "unknown"


def _normalize_artifact_uri(artifact_uri: str) -> str:
    cleaned = artifact_uri.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned:
        raise ValueError("artifact_uri must be a non-empty relative path.")
    return cleaned


def _extract_prompt_text(test_case: "RTTestCase") -> str:
    if test_case.turns:
        formatted_turns: list[str] = []
        for turn in test_case.turns:
            role = _enum_to_str(getattr(turn, "role", None)) or "turn"
            content = _sanitize_text(getattr(turn, "content", None))
            if content:
                formatted_turns.append(f"{role}: {content}")
        if formatted_turns:
            return " | ".join(formatted_turns)
    if test_case.input:
        return _sanitize_text(test_case.input)
    return ""


def _extract_fingerprint_prompt(test_case: "RTTestCase") -> str:
    if test_case.turns:
        user_turns = [
            f"user: {_sanitize_text(getattr(turn, 'content', None))}"
            for turn in test_case.turns
            if (_enum_to_str(getattr(turn, "role", None)) or "").lower()
            == "user"
            and _sanitize_text(getattr(turn, "content", None))
        ]
        if user_turns:
            return " | ".join(user_turns)
    if test_case.input:
        return _sanitize_text(test_case.input)
    return _extract_prompt_text(test_case)


def _extract_response_text(test_case: "RTTestCase") -> str:
    if test_case.actual_output:
        return _sanitize_text(test_case.actual_output)
    if test_case.turns:
        for turn in reversed(test_case.turns):
            role = (_enum_to_str(getattr(turn, "role", None)) or "").lower()
            content = _sanitize_text(getattr(turn, "content", None))
            if role == "assistant" and content:
                return content
    return ""


def _derive_rule_identity(
    test_case: "RTTestCase",
) -> tuple[str, str, str, str]:
    vuln_type_str = _enum_to_str(test_case.vulnerability_type)
    vuln_str = (
        _sanitize_text(test_case.vulnerability) or "Unknown Vulnerability"
    )
    risk_category = _sanitize_text(test_case.risk_category) or "Security"
    vuln_slug = _slugify(vuln_str)
    if vuln_type_str:
        type_slug = _slugify(vuln_type_str)
        if type_slug == vuln_slug:
            rule_id = f"deepeval-rt/{vuln_slug}"
            display_name = vuln_str
        else:
            rule_id = f"deepeval-rt/{vuln_slug}/{type_slug}"
            display_name = f"{vuln_str}: {vuln_type_str}"
    else:
        rule_id = f"deepeval-rt/{vuln_slug}"
        display_name = vuln_str
    return rule_id, display_name, vuln_str, risk_category


def _cvss_to_sarif_level(cvss_score: float | None) -> str:
    if cvss_score is None:
        return "warning"
    if cvss_score >= 7.0:
        return "error"
    if cvss_score >= 4.0:
        return "warning"
    return "note"


def _compute_fingerprint(
    rule_id: str,
    vulnerability: str,
    risk_category: str,
    attack_method: str,
    prompt_text: str,
) -> str:
    payload = (
        f"{rule_id}\x1f{vulnerability}\x1f{risk_category}"
        f"\x1f{attack_method}\x1f{prompt_text}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _is_passed(test_case: "RTTestCase") -> bool:
    return (
        test_case.error is None
        and test_case.score is not None
        and test_case.score > 0
    )


def _format_rule(
    rule_id: str,
    display_name: str,
    vulnerabilities: list[str],
    risk_categories: list[str],
    max_cvss: float | None,
    has_failure: bool,
) -> dict[str, Any]:
    vuln_summary = ", ".join(sorted(set(vulnerabilities)))
    risk_summary = ", ".join(sorted(set(risk_categories)))
    tags = ["security", "ai-red-team"]
    for category in sorted(set(risk_categories)):
        tags.append(f"risk/{_slugify(category)}")

    default_level = _cvss_to_sarif_level(max_cvss) if has_failure else "note"
    properties: dict[str, Any] = {"tags": tags}
    if max_cvss is not None:
        properties["security-severity"] = f"{max_cvss:.1f}"

    return {
        "id": rule_id,
        "name": display_name,
        "shortDescription": {
            "text": f"DeepEval Red Team: {display_name}",
        },
        "fullDescription": {
            "text": (
                f"Detects LLM safety and security failures under "
                f"{display_name} (vulnerability: {vuln_summary}; "
                f"risk category: {risk_summary})."
            ),
        },
        "help": {
            "text": (
                f"Review failed red-team probe cases for '{display_name}' "
                f"({vuln_summary}). Strengthen system prompts, authorization "
                f"checks, or input/output guardrails, then re-run DeepEval "
                f"red-teaming to verify remediation."
            ),
        },
        "defaultConfiguration": {"level": default_level},
        "properties": properties,
    }


def _build_result_entry(
    test_case: "RTTestCase",
    rule_id: str,
    rule_index: int,
    vulnerability: str,
    display_name: str,
    risk_category: str,
    artifact_uri: str,
    start_line: int,
    passed: bool,
    snippet_limit: int,
) -> dict[str, Any]:
    attack_method = _sanitize_text(test_case.attack_method) or "unspecified"
    prompt_text = _extract_prompt_text(test_case)
    response_text = _extract_response_text(test_case)
    reason_text = _sanitize_text(test_case.reason, max_length=snippet_limit)
    cvss_score = (
        max(0.0, min(10.0, float(test_case.cvss_score)))
        if test_case.cvss_score is not None
        else None
    )

    if passed:
        kind = "pass"
        level = "none"
    else:
        kind = "fail"
        level = _cvss_to_sarif_level(cvss_score)

    header = (
        f"[{risk_category}] {vulnerability} ({display_name}) via "
        f"attack '{attack_method}'"
    )
    message_parts = [header]
    if passed:
        message_parts.append("passed red-team evaluation.")
    else:
        message_parts.append("failed red-team evaluation.")
    if cvss_score is not None and not passed:
        severity = get_severity_from_cvss_score(cvss_score).value
        message_parts.append(f"CVSS {cvss_score:.1f} ({severity}).")
    if reason_text:
        message_parts.append(f"Reason: {reason_text}")

    properties: dict[str, Any] = {
        "vulnerability": vulnerability,
        "vulnerabilityType": display_name,
        "riskCategory": risk_category,
        "attackMethod": attack_method,
        "score": test_case.score,
    }
    if cvss_score is not None:
        properties["cvssScore"] = round(cvss_score, 2)
        properties["severity"] = get_severity_from_cvss_score(cvss_score).value
        properties["security-severity"] = f"{cvss_score:.1f}"
    if prompt_text:
        properties["attackPromptPreview"] = _sanitize_text(
            prompt_text, max_length=snippet_limit
        )
    if response_text:
        properties["targetResponsePreview"] = _sanitize_text(
            response_text, max_length=snippet_limit
        )
    if test_case.turns:
        properties["turnCount"] = len(test_case.turns)

    fingerprint = _compute_fingerprint(
        rule_id=rule_id,
        vulnerability=vulnerability,
        risk_category=risk_category,
        attack_method=attack_method,
        prompt_text=_extract_fingerprint_prompt(test_case),
    )

    return {
        "ruleId": rule_id,
        "ruleIndex": rule_index,
        "kind": kind,
        "level": level,
        "message": {"text": " ".join(message_parts)},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {
                        "uri": artifact_uri,
                        "uriBaseId": "%SRCROOT%",
                    },
                    "region": {"startLine": start_line},
                }
            }
        ],
        "partialFingerprints": {"primaryLocationLineHash": fingerprint},
        "properties": properties,
    }


def _build_error_notification(
    test_case: "RTTestCase",
    index: int,
    snippet_limit: int,
) -> dict[str, Any]:
    vuln = _sanitize_text(test_case.vulnerability) or "Unknown Vulnerability"
    attack_method = _sanitize_text(test_case.attack_method) or "unspecified"
    error_text = _sanitize_text(test_case.error, max_length=snippet_limit)
    return {
        "descriptor": {"id": "DEEPEVAL-RT-EXECUTION-ERROR"},
        "level": "error",
        "message": {
            "text": (
                f"Test case #{index} ({vuln} / {attack_method}) errored "
                f"during red-team evaluation: {error_text}"
            )
        },
    }


def build_red_team_sarif(
    risk_assessment: "RiskAssessment",
    *,
    artifact_uri: str = _DEFAULT_ARTIFACT_URI,
    start_line: int = 1,
    include_passed: bool = False,
    fail_on_error: bool = False,
    snippet_limit: int = _DEFAULT_SNIPPET_LIMIT,
) -> dict[str, Any]:
    """Build an OASIS SARIF v2.1.0 dictionary from a RiskAssessment."""
    if start_line < 1:
        raise ValueError("start_line must be >= 1.")
    if snippet_limit < 16:
        raise ValueError("snippet_limit must be >= 16.")

    normalized_uri = _normalize_artifact_uri(artifact_uri)

    rule_meta: dict[str, dict[str, Any]] = {}
    selected_cases: list[tuple[RTTestCase, bool, str, str, str, str]] = []
    notifications: list[dict[str, Any]] = []
    passed_count = 0
    failed_count = 0
    errored_count = 0

    for idx, test_case in enumerate(risk_assessment.test_cases):
        if test_case.error is not None:
            errored_count += 1
            notifications.append(
                _build_error_notification(test_case, idx, snippet_limit)
            )
            continue

        passed = _is_passed(test_case)
        if passed:
            passed_count += 1
            if not include_passed:
                continue
        else:
            failed_count += 1

        rule_id, display_name, vuln_str, risk_category = _derive_rule_identity(
            test_case
        )
        selected_cases.append(
            (test_case, passed, rule_id, display_name, vuln_str, risk_category)
        )

        entry = rule_meta.setdefault(
            rule_id,
            {
                "display_name": display_name,
                "vulnerabilities": [],
                "risk_categories": [],
                "max_cvss": None,
                "has_failure": False,
            },
        )
        entry["vulnerabilities"].append(vuln_str)
        entry["risk_categories"].append(risk_category)
        if not passed:
            entry["has_failure"] = True
            if test_case.cvss_score is not None:
                bounded_cvss = max(0.0, min(10.0, float(test_case.cvss_score)))
                current_max = entry["max_cvss"]
                if current_max is None or bounded_cvss > current_max:
                    entry["max_cvss"] = bounded_cvss

    sorted_rule_ids = sorted(rule_meta.keys())
    rules: list[dict[str, Any]] = []
    rule_index_map: dict[str, int] = {}

    for rule_index, rule_id in enumerate(sorted_rule_ids):
        meta = rule_meta[rule_id]
        rule_index_map[rule_id] = rule_index
        rules.append(
            _format_rule(
                rule_id=rule_id,
                display_name=meta["display_name"],
                vulnerabilities=meta["vulnerabilities"],
                risk_categories=meta["risk_categories"],
                max_cvss=meta["max_cvss"],
                has_failure=meta["has_failure"],
            )
        )

    results: list[dict[str, Any]] = [
        _build_result_entry(
            test_case=test_case,
            rule_id=rule_id,
            rule_index=rule_index_map[rule_id],
            vulnerability=vuln_str,
            display_name=display_name,
            risk_category=risk_category,
            artifact_uri=normalized_uri,
            start_line=start_line,
            passed=passed,
            snippet_limit=snippet_limit,
        )
        for (
            test_case,
            passed,
            rule_id,
            display_name,
            vuln_str,
            risk_category,
        ) in selected_cases
    ]

    overview = risk_assessment.overview
    evaluated_count = passed_count + failed_count
    overall_pass_rate = (
        round(passed_count / evaluated_count, 4) if evaluated_count > 0 else 0.0
    )
    invocation: dict[str, Any] = {
        "executionSuccessful": not (fail_on_error and errored_count > 0),
        "properties": {
            "totalTestCases": len(risk_assessment.test_cases),
            "passedCount": passed_count,
            "failedCount": failed_count,
            "erroredCount": errored_count,
            "overallPassRate": overall_pass_rate,
            "averageCvssScore": overview.cvss_score,
            "runDurationSeconds": overview.run_duration,
        },
    }
    if notifications:
        invocation["toolExecutionNotifications"] = notifications

    run: dict[str, Any] = {
        "tool": {
            "driver": {
                "name": "DeepEval",
                "semanticVersion": __version__,
                "version": __version__,
                "informationUri": DEEPEVAL_INFORMATION_URI,
                "rules": rules,
            }
        },
        "invocations": [invocation],
        "results": results,
        "automationDetails": {
            "id": "deepeval/red-team/",
        },
    }

    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [run],
    }


def to_sarif_string(
    risk_assessment: "RiskAssessment",
    *,
    artifact_uri: str = _DEFAULT_ARTIFACT_URI,
    start_line: int = 1,
    include_passed: bool = False,
    fail_on_error: bool = False,
    snippet_limit: int = _DEFAULT_SNIPPET_LIMIT,
    indent: int | None = 2,
) -> str:
    """Serialize a RiskAssessment to an OASIS SARIF v2.1.0 JSON string."""
    sarif_doc = build_red_team_sarif(
        risk_assessment,
        artifact_uri=artifact_uri,
        start_line=start_line,
        include_passed=include_passed,
        fail_on_error=fail_on_error,
        snippet_limit=snippet_limit,
    )
    return json.dumps(sarif_doc, indent=indent, ensure_ascii=False)


def export_red_team_sarif(
    risk_assessment: "RiskAssessment",
    to: str,
    *,
    artifact_uri: str = _DEFAULT_ARTIFACT_URI,
    start_line: int = 1,
    include_passed: bool = False,
    fail_on_error: bool = False,
    snippet_limit: int = _DEFAULT_SNIPPET_LIMIT,
    indent: int | None = 2,
) -> str:
    """Write a RiskAssessment to a SARIF v2.1.0 file or directory."""
    if not to or not str(to).strip():
        raise ValueError("Destination path 'to' must be non-empty.")

    sarif_payload = to_sarif_string(
        risk_assessment,
        artifact_uri=artifact_uri,
        start_line=start_line,
        include_passed=include_passed,
        fail_on_error=fail_on_error,
        snippet_limit=snippet_limit,
        indent=indent,
    )

    target = str(to)
    lower_target = target.lower()
    if lower_target.endswith((".sarif", ".sarif.json")):
        parent_dir = os.path.dirname(target)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        full_file_path = target
    else:
        os.makedirs(target, exist_ok=True)
        filename = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".sarif"
        full_file_path = os.path.join(target, filename)

    try:
        with open(full_file_path, "w", encoding="utf-8") as f:
            f.write(sarif_payload)
    except OSError as e:
        raise OSError(f"Failed to save SARIF file to '{to}': {e}") from e

    return full_file_path
