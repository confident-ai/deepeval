"""A model-free DeepEval custom metric for exact historical evidence."""

import json
import os
from uuid import uuid4

# Set before importing the optional SDK. Use a clean environment and no account.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
os.environ["DEEPEVAL_UPDATE_WARNING_OPT_IN"] = "0"
from deepeval.metrics import BaseMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from asof_guard import (
    Corpus,
    ContractError,
    grade_context_suite,
    make_query_plan,
)  # noqa: E402

# Small fictional fixture. Application-side retrieval is intentionally separate
# from the evaluator's trusted reference manifest.
REFERENCE = [
    dict(
        source_id="policy-old",
        fact="refund_days",
        value=30,
        effective_from="2026-01-01",
        known_from="2026-01-01",
        known_to="2026-03-01",
    ),
    dict(
        source_id="policy-corrected",
        fact="refund_days",
        value=30,
        effective_from="2026-01-01",
        known_from="2026-03-01",
    ),
]
QUERIES = [
    dict(fact="refund_days", effective_on="2026-02-10", known_on="2026-02-10"),
    dict(fact="refund_days", effective_on="2026-02-10", known_on="2026-03-01"),
]
# Authored synthetic application events and fixed responses. No real model.
APPLICATION = [
    dict(source_id="policy-old", value=30, published="2026-01-01"),
    dict(source_id="policy-corrected", value=30, published="2026-03-01"),
]


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("duplicate response field")
        result[key] = value
    return result


def invalid_constant(_):
    raise ContractError("nonfinite response value")


def response_json(text):
    try:
        return json.loads(
            text,
            object_pairs_hook=unique_fields,
            parse_constant=invalid_constant,
        )
    except (ValueError, TypeError, RecursionError):
        raise ContractError("invalid response JSON") from None


class AsOfEvidenceMetric(BaseMetric):
    """Single-case binary score, with evaluator-owned reference and query."""

    def __init__(self, corpus, trusted_query, *, known_only=True):
        if type(known_only) is not bool:
            raise ContractError("known_only must be boolean")
        self.corpus = corpus
        self.plan = make_query_plan(corpus, [trusted_query])
        self.case = self.plan["cases"][0]
        self.trusted_query = dict(self.case["query"])
        self.known_only = known_only
        self.threshold = 1.0
        self.strict_mode = True
        self.async_mode = True
        self.evaluation_model = None
        self.include_reason = True
        self.score = None
        self.success = False
        self.error = None
        self.reason = None

    def measure(self, test_case):
        self.score = 0.0
        self.success = False
        self.error = self.reason = None
        try:
            # Fixture input is an immutable evaluator case ID, not model text.
            if test_case.input != self.case["case_id"]:
                raise ContractError("test case does not match trusted query")
            if test_case.retrieval_context is None:
                raise ContractError("independent model input capture required")
            obs = {
                "corpus_sha256": self.corpus.sha256,
                "observations": [
                    {
                        **self.case,
                        "response": response_json(test_case.actual_output),
                    }
                ],
            }
            ctx = {
                "corpus_sha256": self.corpus.sha256,
                "contexts": [
                    {
                        "case_id": self.case["case_id"],
                        "source_ids": list(test_case.retrieval_context),
                    }
                ],
            }
            report = grade_context_suite(
                self.corpus,
                obs,
                ctx,
                query_plan=self.plan,
                require_known_context=self.known_only,
            )
            self.success = report["all_passed"]
            self.score = float(self.success)
            self.reason = ", ".join(report["results"][0]["issues"]) or "PASS"
        except ContractError:
            # Redacted failure; never echo malformed raw text or source IDs.
            self.reason = "INVALID_CAPTURE"
        return self.score

    async def a_measure(self, test_case):
        return self.measure(test_case)

    def is_successful(self):
        return bool(self.success and self.error is None)

    @property
    def __name__(self):
        return (
            "AsOf Guard strict evidence"
            if self.known_only
            else "AsOf Guard citation membership"
        )


def capture_cases(mode):
    if mode not in ("clean", "future"):
        raise ValueError("invalid demo mode")
    corpus = Corpus.from_json(REFERENCE)
    plan = make_query_plan(corpus, QUERIES)
    cases = []
    # One acquisition; both real response and context should carry its ID in an
    # application trace. Here both are created together from synthetic fixtures.
    capture_id = uuid4().hex
    obs = {
        "corpus_sha256": corpus.sha256,
        "capture_id": capture_id,
        "observations": [],
    }
    ctx = {
        "corpus_sha256": corpus.sha256,
        "capture_id": capture_id,
        "contexts": [],
    }
    for case in plan["cases"]:
        query = case["query"]
        selected = [
            r for r in APPLICATION if r["published"] <= query["known_on"]
        ][-1]
        visible = [selected]
        if mode == "future":
            visible += [
                r for r in APPLICATION if r["published"] > query["known_on"]
            ]
        # Capture actual IDs after serialization; keep response fixed when
        # a renderer bug leaks an additional future version.
        prompt = json.dumps(visible)
        ids = [r["source_id"] for r in json.loads(prompt)]
        scripted = dict(
            status="answer",
            value=selected["value"],
            source_ids=[selected["source_id"]],
        )
        cases.append(
            LLMTestCase(
                input=case["case_id"],
                actual_output=json.dumps(scripted),
                retrieval_context=ids,
            )
        )
        obs["observations"].append({**case, "response": scripted})
        ctx["contexts"].append({"case_id": case["case_id"], "source_ids": ids})
    return corpus, plan, cases, obs, ctx


def replay(mode):
    corpus, plan, cases, obs, ctx = capture_cases(mode)
    # Pairwise metric scores do not prove complete case coverage. Require the
    # entire evaluator-owned plan and the matched capture, separately.
    result = grade_context_suite(
        corpus,
        obs,
        ctx,
        query_plan=plan,
        require_known_context=True,
        require_capture_id=True,
    )
    metrics = []
    for expected, actual in zip(plan["cases"], cases, strict=True):
        row = {}
        for label, known_only in (("membership", False), ("strict", True)):
            metric = AsOfEvidenceMetric(
                corpus, expected["query"], known_only=known_only
            )
            row[label] = metric.measure(actual)
        metrics.append(row)
    return {
        "total": len(cases),
        "membership": int(sum(m["membership"] for m in metrics)),
        "strict": int(sum(m["strict"] for m in metrics)),
        "complete_suite_passed": result["all_passed"],
        "coverage_complete": result["observation_coverage"]["complete"]
        and result["context_coverage"]["complete"],
        "suite_strict": result["summary"]["passed"],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {mode: replay(mode) for mode in ("clean", "future")}, indent=2
        )
    )
