"""Deterministic DeepEval metric backed by FrameLang task contracts."""
from __future__ import annotations

import math
from typing import Any, Optional

from deepeval.metrics import BaseMetric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams


class FrameLangContractMetric(BaseMetric):
    """Evaluate an output against a FrameLang TaskSpec without an LLM judge.

    This metric answers a deliberately narrow question: did the candidate
    output pass every deterministic validator declared by the FrameLang task?

    A passing structural contract does not establish factual correctness,
    semantic quality, policy compliance outside the supplied validators, or
    safety of downstream actions. Pair this metric with semantic/safety
    evaluators and application-level authorization checks where appropriate.
    """

    _required_params = [SingleTurnParams.ACTUAL_OUTPUT]

    def __init__(
        self,
        task: Any,
        threshold: Optional[float] = 1.0,
        include_reason: bool = True,
        verbose_mode: bool = False,
        flaky: bool = False,
        validator_registry: Any = None,
    ):
        if task is None:
            raise ValueError("FrameLangContractMetric requires a FrameLang TaskSpec.")
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("threshold must be None or a finite number in [0, 1].")

        if validator_registry is None:
            try:
                from framelang import ValidatorRegistry
            except ImportError as exc:
                raise ImportError(
                    "FrameLangContractMetric requires the optional 'framelang-ai' "
                    "package. Install it with: pip install framelang-ai"
                ) from exc
            validator_registry = ValidatorRegistry()

        if not callable(getattr(validator_registry, "validate", None)):
            raise TypeError("validator_registry must provide validate(output, task).")

        self.task = task
        self.validator_registry = validator_registry
        self.threshold = threshold
        self.include_reason = include_reason
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.async_mode = False
        self.model = None
        self.using_native_model = False

    @property
    def __name__(self) -> str:
        return f"FrameLang Contract ({getattr(self.task, 'name', 'unnamed')})"

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case, self._required_params, None, None, self
        )
        self.test_case = test_case

        with metric_progress_indicator(
            self,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            report = self.validator_registry.validate(
                test_case.actual_output or "", self.task
            )
            passed = getattr(report, "ok", None)
            if not isinstance(passed, bool):
                raise TypeError(
                    "FrameLang validator must return a ValidationReport "
                    "with a boolean 'ok' field."
                )

            self.score = 1.0 if passed else 0.0
            self.success = self.is_successful()
            self.reason = self._generate_reason(report)
            issue_lines = [
                f"{getattr(issue, 'code', 'validation_failed')}: "
                f"{getattr(issue, 'message', 'Validator rejected the output')}"
                for issue in getattr(report, "issues", ())
            ]
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Contract: {getattr(self.task, 'name', 'unnamed')}",
                    f"Validators passed: {passed}",
                    *(issue_lines or ["No validator issues reported."]),
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        # FrameLang's validators are local and deterministic; no async model
        # request is made. Reuse the sync path for identical behavior.
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    def _generate_reason(self, report: Any) -> Optional[str]:
        if not self.include_reason:
            return None
        if report.ok:
            return "All declared FrameLang validators passed."
        issues = [
            f"{getattr(issue, 'code', 'validation_failed')}: "
            f"{getattr(issue, 'message', 'Validator rejected the output')}"
            for issue in getattr(report, "issues", ())
        ]
        return "; ".join(issues) or "A FrameLang validator rejected the output."
