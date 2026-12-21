import json
from typing import Any, Optional, Protocol

from pydantic import ValidationError

from ..schema import CodeFindingsList

HARNESS_PROVIDERS = ("codex", "claude-code", "cursor")
PROVIDERS = ("deepeval",) + HARNESS_PROVIDERS

IMPORT_NAME = {
    "codex": "openai_codex",
    "claude-code": "claude_agent_sdk",
    "cursor": "cursor_sdk",
}
PIP_NAME = {
    "codex": "openai-codex",
    "claude-code": "claude-agent-sdk",
    "cursor": "cursor-sdk",
}
ENV_KEY = {
    "codex": "OPENAI_API_KEY",
    "claude-code": "ANTHROPIC_API_KEY",
    "cursor": "CURSOR_API_KEY",
}


OUTPUT_FORMAT_INSTRUCTION = """

Analyze ONLY the code provided above. Do not access the filesystem, run \
commands, or use any tools.

Respond with ONLY a single JSON object and nothing else (no markdown fences, \
no prose). It MUST match this schema exactly:

{
  "findings": [
    {
      "filePath": "<repository-relative path>",
      "lineStart": <integer>,
      "lineEnd": <integer, optional>,
      "vulnerability": "<one of deepteam's vulnerability names>",
      "vulnerabilityType": "<the specific subtype>",
      "severity": "low | medium | high | critical",
      "reason": "<why this code is vulnerable>",
      "recommendation": "<suggested fix, optional>",
      "codeSnippet": "<the offending code excerpt, optional>"
    }
  ]
}

If there are no vulnerabilities, respond with {"findings": []}.
"""


class ScanEngine(Protocol):
    """
    Turns a scan prompt into a CodeFindingsList.
    """

    def generate_findings(self, prompt: str) -> CodeFindingsList: ...

    async def a_generate_findings(self, prompt: str) -> CodeFindingsList: ...


def missing_sdk(provider: str) -> ImportError:
    pkg = PIP_NAME[provider]
    return ImportError(
        f"The '{provider}' provider requires the {pkg} SDK. Install it with "
        f"`poetry add {pkg}` (or `pip install {pkg}`), or omit --provider to "
        f"use the built-in scanner."
    )


def _as_findings_list(data: Any) -> CodeFindingsList:
    if isinstance(data, list):
        data = {"findings": data}
    return CodeFindingsList.model_validate(data)


def extract_findings(text: Optional[str]) -> CodeFindingsList:
    """
    Parse a harness's free-form text answer into CodeFindingsList.
    """
    if not text or not text.strip():
        return CodeFindingsList(findings=[])

    raw = text.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    else:
        if isinstance(data, (dict, list)):
            # Top-level JSON parsed cleanly: surface schema errors directly.
            return _as_findings_list(data)

    decoder = json.JSONDecoder()
    list_match: Optional[CodeFindingsList] = None
    idx = 0
    while idx < len(raw):
        if raw[idx] not in "{[":
            idx += 1
            continue
        try:
            candidate, end = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            idx += 1
            continue

        if isinstance(candidate, dict):
            if "findings" in candidate:
                # Embedded findings object: do not hide ValidationError.
                # Dicts without "findings" must not shadow a later payload.
                return CodeFindingsList.model_validate(candidate)
        elif isinstance(candidate, list) and (
            list_match is None or not list_match.findings
        ):
            try:
                parsed_list = CodeFindingsList.model_validate(
                    {"findings": candidate}
                )
            except ValidationError:
                idx += 1
                continue
            # Prefer a later nonempty findings array over an incidental [].
            if list_match is None or parsed_list.findings:
                list_match = parsed_list
            # Do not re-scan objects nested inside an accepted findings array.
            idx = end
            continue
        idx += 1

    if list_match is not None:
        return list_match
    raise ValueError("Could not parse findings JSON from harness output.")
