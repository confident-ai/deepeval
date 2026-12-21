import json

import pytest
from pydantic import ValidationError

from deepeval.red_team.code_scanner.engines.base import extract_findings
from deepeval.red_team.code_scanner.schema import CodeFindingsList


def _finding(**overrides):
    finding = {
        "filePath": "app.py",
        "lineStart": 12,
        "vulnerability": "SSRF",
        "vulnerabilityType": "port_scanning",
        "severity": "high",
        "reason": "user-controlled URL is fetched",
        "recommendation": "validate the host",
        "codeSnippet": "requests.get(url)",
    }
    finding.update(overrides)
    return finding


def _payload(*findings):
    return {"findings": list(findings) if findings else [_finding()]}


class TestExtractFindings:
    def test_raw_json_with_backticks_in_recommendation_and_snippet(self):
        rec = "Replace with:\n```python\nsafe_get(url)\n```"
        snippet = "```python\nrequests.get(url)\n```"
        raw = json.dumps(
            _payload(_finding(recommendation=rec, codeSnippet=snippet))
        )
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].recommendation == rec
        assert result.findings[0].codeSnippet == snippet

    def test_fenced_json_with_backticks_in_recommendation_and_snippet(self):
        rec = "Use a allowlist, e.g.\n```python\nALLOWED = {...}\n```"
        snippet = "```\nrequests.get(url)\n```"
        body = json.dumps(
            _payload(_finding(recommendation=rec, codeSnippet=snippet)),
            indent=2,
        )
        raw = f"```json\n{body}\n```"
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].recommendation == rec
        assert result.findings[0].codeSnippet == snippet

    def test_prose_with_earlier_non_json_fence_then_findings(self):
        payload = json.dumps(_payload())
        raw = (
            "Here is a sketch of the call site:\n"
            "```python\n"
            "requests.get(url)\n"
            "```\n"
            "Findings:\n"
            f"{payload}\n"
        )
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].filePath == "app.py"

    def test_prose_with_braces_around_findings_object(self):
        payload = json.dumps(_payload())
        raw = f"Checked {{app.py}}: {payload} (see {{notes}})"
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].lineStart == 12

    def test_prose_wrapping_bare_json_array_of_two_findings(self):
        findings = [
            _finding(filePath="a.py", lineStart=1),
            _finding(filePath="b.py", lineStart=2),
        ]
        raw = f"Scan complete:\n{json.dumps(findings)}\nDone."
        result = extract_findings(raw)
        assert [f.filePath for f in result.findings] == ["a.py", "b.py"]

    @pytest.mark.parametrize("text", [None, "", "   ", "\n\t"])
    def test_empty_input_returns_empty_findings(self, text):
        result = extract_findings(text)
        assert result == CodeFindingsList(findings=[])

    def test_unparseable_prose_raises_value_error(self):
        with pytest.raises(ValueError, match="Could not parse findings JSON"):
            extract_findings("No JSON here, just a summary of the scan.")

    def test_valid_json_with_invalid_schema_raises_validation_error(self):
        raw = json.dumps(_payload(_finding(severity="extreme")))
        with pytest.raises(ValidationError):
            extract_findings(raw)

    def test_fenced_json_with_invalid_schema_raises_validation_error(self):
        body = json.dumps(_payload(_finding(severity="extreme")))
        with pytest.raises(ValidationError):
            extract_findings(f"```json\n{body}\n```")

    def test_clean_json_object_and_array_still_parse(self):
        obj = extract_findings(json.dumps(_payload()))
        assert len(obj.findings) == 1
        arr = extract_findings(
            json.dumps([_finding(), _finding(filePath="b.py")])
        )
        assert [f.filePath for f in arr.findings] == ["app.py", "b.py"]
        empty = extract_findings('{"findings": []}')
        assert empty.findings == []

    def test_prose_array_keeps_findings_when_item_has_findings_key(self):
        item = _finding()
        item["findings"] = []
        raw = f"Scan complete:\n{json.dumps([item])}\nDone."
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].filePath == "app.py"

    def test_nested_findings_object_inside_wrapper_dict(self):
        raw = 'meta: {"note": "ok", "payload": ' + json.dumps(_payload()) + "}"
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].filePath == "app.py"

    def test_empty_array_in_prose_does_not_hide_later_fenced_findings_array(
        self,
    ):
        findings = [
            _finding(filePath="a.py", lineStart=1),
            _finding(filePath="b.py", lineStart=2),
        ]
        raw = (
            "Initialized items = [] before scanning.\n"
            "```json\n"
            f"{json.dumps(findings)}\n"
            "```\n"
        )
        result = extract_findings(raw)
        assert [f.filePath for f in result.findings] == ["a.py", "b.py"]

    def test_unrelated_dict_does_not_hide_later_findings_object(self):
        raw = 'meta {"foo": "bar"} then ' + json.dumps(_payload())
        result = extract_findings(raw)
        assert len(result.findings) == 1
        assert result.findings[0].filePath == "app.py"

    def test_unrelated_dict_does_not_hide_later_findings_array(self):
        findings = [
            _finding(filePath="a.py", lineStart=1),
            _finding(filePath="b.py", lineStart=2),
        ]
        raw = 'meta {"foo": "bar"} then ' + json.dumps(findings)
        result = extract_findings(raw)
        assert [f.filePath for f in result.findings] == ["a.py", "b.py"]
