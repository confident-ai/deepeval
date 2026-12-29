from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from deepeval.evaluate.types import EvaluationResult


@dataclass(frozen=True)
class ClassifierCalibrationSummary:
    """Coverage and agreement for a binary classifier on a labeled panel."""

    classifier_name: str
    expected_passes: int
    expected_failures: int
    true_passes: int
    true_failures: int
    false_passes: Tuple[str, ...]
    false_failures: Tuple[str, ...]
    abstentions: Tuple[str, ...]
    errors: Tuple[str, ...]
    missing: Tuple[str, ...]
    invalid: Tuple[str, ...]

    @property
    def planned(self) -> int:
        return self.expected_passes + self.expected_failures

    @property
    def decided_failures(self) -> int:
        """Human-labeled failures that received a binary judge decision."""
        return self.true_failures + len(self.false_passes)

    @property
    def decided(self) -> int:
        return (
            self.true_passes + len(self.false_failures) + self.decided_failures
        )

    @property
    def coverage(self) -> Optional[float]:
        return self.decided / self.planned if self.planned else None

    @property
    def agreement(self) -> Optional[float]:
        if not self.decided:
            return None
        return (self.true_passes + self.true_failures) / self.decided

    @property
    def false_pass_rate(self) -> Optional[float]:
        """Fraction of decided human failures that the classifier passed."""
        if not self.decided_failures:
            return None
        return len(self.false_passes) / self.decided_failures

    @property
    def false_pass_wilson_upper(self) -> Optional[float]:
        """Upper endpoint of the two-sided 95% Wilson interval."""
        n = self.decided_failures
        p = self.false_pass_rate
        if p is None:
            return None
        z = 1.959963984540054
        z_squared = z * z
        margin = z * sqrt(p * (1 - p) / n + z_squared / (4 * n * n))
        return min(
            1.0, (p + z_squared / (2 * n) + margin) / (1 + z_squared / n)
        )

    @property
    def false_fail_rate(self) -> Optional[float]:
        """Fraction of decided human passes that the classifier failed."""
        n = self.true_passes + len(self.false_failures)
        return len(self.false_failures) / n if n else None


def summarize_classifier_calibration(
    result: "EvaluationResult",
    *,
    classifier_name: str,
    expected_labels: Mapping[str, str],
    pass_label: str = "pass",
    fail_label: str = "fail",
    abstain_label: Optional[str] = None,
) -> ClassifierCalibrationSummary:
    """Compare an evaluation result with a complete, independently labeled panel.

    Key `expected_labels` by the explicit, unique test case names used in the
    run. The function joins by name, so result order is irrelevant and missing
    cases stay in the coverage denominator. Rows with no classification are
    missing. A recorded classification with neither a label nor an error is an
    abstention.
    A third label can also be designated as an explicit abstention.

    Rates are conditional on binary decisions except for coverage, which uses
    the entire planned panel. Missing, errored, abstained, or invalid verdicts
    are never counted as successful decisions. This function makes no judge
    calls and leaves the evaluation result unchanged.
    """
    decision_labels = (pass_label, fail_label)
    labels = decision_labels + (
        (abstain_label,) if abstain_label is not None else ()
    )
    if not all(
        isinstance(label, str) and label.strip() for label in labels
    ) or len(set(labels)) != len(labels):
        raise ValueError(
            "Decision and abstention labels must be distinct and non-empty."
        )

    for name, expected in expected_labels.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or expected not in decision_labels
        ):
            raise ValueError(
                "Expected labels must map non-empty test case names to a pass or fail label."
            )

    by_name = {}
    for test_result in result.test_results:
        name = test_result.name
        if name not in expected_labels:
            raise ValueError(
                f"Test result {name!r} is outside the calibration panel."
            )
        if name in by_name:
            raise ValueError(f"Duplicate test result name {name!r}.")
        by_name[name] = test_result

    true_passes = true_failures = 0
    false_passes, false_failures, abstentions, errors, missing, invalid = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for name, expected in expected_labels.items():
        row = by_name.get(name)
        classifications = (
            [
                item
                for item in (row.classifications or [])
                if item.name == classifier_name
            ]
            if row is not None
            else []
        )
        if not classifications:
            missing.append(name)
        elif len(classifications) != 1:
            invalid.append(name)
        else:
            classification = classifications[0]
            label = classification.label
            if classification.error is not None:
                errors.append(name)
            elif classification.expected_label not in (None, expected):
                invalid.append(name)
            elif label is None or label == abstain_label:
                abstentions.append(name)
            elif label not in decision_labels:
                invalid.append(name)
            elif label == pass_label:
                if expected == pass_label:
                    true_passes += 1
                else:
                    false_passes.append(name)
            elif expected == fail_label:
                true_failures += 1
            else:
                false_failures.append(name)

    expected_passes = sum(
        label == pass_label for label in expected_labels.values()
    )
    return ClassifierCalibrationSummary(
        classifier_name=classifier_name,
        expected_passes=expected_passes,
        expected_failures=len(expected_labels) - expected_passes,
        true_passes=true_passes,
        true_failures=true_failures,
        false_passes=tuple(false_passes),
        false_failures=tuple(false_failures),
        abstentions=tuple(abstentions),
        errors=tuple(errors),
        missing=tuple(missing),
        invalid=tuple(invalid),
    )
