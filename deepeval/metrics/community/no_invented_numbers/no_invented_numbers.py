from typing import List, Optional

from deepeval.metrics import BaseMetric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

from .numbers import check


class NoInventedNumbersMetric(BaseMetric):
    """Deterministic check that every number in `actual_output` appears in
    `retrieval_context` (or `context`) or in `input`.

    Score = supported numbers / all numbers in the output (1.0 when the output
    states no numbers). No LLM judge. The reason lists the unsupported values.
    """

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]

    def __init__(
        self,
        threshold: float = 1.0,
        rel_tol: float = 0.0,
        verbose_mode: bool = False,
    ):
        self.threshold = threshold
        self.rel_tol = rel_tol
        self.verbose_mode = verbose_mode
        self.include_reason = True
        self.strict_mode = threshold >= 1.0

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case,
            self._required_params,
            None,
            None,
            self,
            None,
            test_case.multimodal,
        )
        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            sources = list(
                test_case.retrieval_context or test_case.context or []
            )
            report = check(
                test_case.actual_output or "",
                sources,
                test_case.input or "",
                rel_tol=self.rel_tol,
            )
            self.score = report.score
            self.success = self.score >= self.threshold
            if report.passed:
                self.reason = "Every number in the output appears in the context or input."
            else:
                self.reason = (
                    "Numbers not found in the context or input: "
                    + ", ".join(report.unsupported)
                )
            if self.verbose_mode:
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Supported: {report.supported}",
                        f"Unsupported: {report.unsupported}",
                        f"Score: {self.score:.2f}",
                    ],
                )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    def is_successful(self) -> bool:
        try:
            return bool(self.success)
        except AttributeError:
            return False

    @property
    def __name__(self):
        return "No Invented Numbers"
