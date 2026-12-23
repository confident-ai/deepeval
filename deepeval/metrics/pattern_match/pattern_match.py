import re
from typing import List, Optional

from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams


class PatternMatchMetric(BaseMetric):
    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether the whole actual_output matches the regular expression given in the `pattern` argument.",
        use_when=[
            "The output must have a fixed textual format, such as an email address, a date or an ID.",
            "You need a free, repeatable format check with no model call.",
        ],
        avoid_when=[
            "The output must be JSON that fits a schema; use json_correctness.",
            "The output must equal one known string; use exact_match.",
        ],
        concern=EvaluatorConcern.FORMAT,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="The score is binary: 1 means the entire actual_output matches the pattern, 0 means it does not.",
    )

    def __init__(
        self,
        pattern: str,
        regex: bool = True,
        ignore_case: bool = False,
        threshold: Optional[float] = 1.0,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        if not isinstance(pattern, str):
            raise TypeError(
                f"pattern must be a string, got {type(pattern).__name__}"
            )

        self.pattern = pattern.strip()
        self.regex = regex
        self.ignore_case = ignore_case
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.threshold = threshold

        flags = re.IGNORECASE if ignore_case else 0
        compiled_pattern = self.pattern if regex else re.escape(self.pattern)
        try:
            self._compiled_pattern = re.compile(compiled_pattern, flags)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern: {pattern} — {e}")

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
            actual = test_case.actual_output.strip()
            full_match = self._compiled_pattern.fullmatch(actual)

            self.score = 1.0 if full_match else 0.0
            self.reason = (
                "The actual output fully matches the pattern."
                if full_match
                else "The actual output does not match the pattern."
            )
            self.success = self.is_successful()

            if self.verbose_mode:
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Pattern: {self.pattern}",
                        f"Actual: {actual}",
                        f"Score: {self.score:.2f}",
                        f"Reason: {self.reason}",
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

    @property
    def __name__(self):
        return "Pattern Match"
