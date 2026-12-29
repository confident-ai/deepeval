from typing import Dict, List

from pydantic import BaseModel, Field


class PerClassAgreement(BaseModel):
    """Agreement statistics for a single label."""

    label: str
    first_count: int = Field(
        description="Number of items the first rater gave this label."
    )
    second_count: int = Field(
        description="Number of items the second rater gave this label."
    )
    agreed_count: int = Field(
        description="Number of items both raters gave this label."
    )
    agreement: float = Field(
        description=(
            "Of the items at least one rater gave this label, the "
            "fraction both raters gave this label."
        )
    )


class JudgeAgreementResult(BaseModel):
    """Result of comparing two sets of categorical ratings."""

    kappa: float = Field(description="Cohen's kappa.")
    observed_agreement: float = Field(
        description="Fraction of items both raters labelled the same."
    )
    expected_agreement: float = Field(
        description=(
            "Agreement expected by chance given each rater's label "
            "frequencies."
        )
    )
    num_items: int = Field(description="Number of items rated.")
    labels: List[str] = Field(
        description="Sorted list of labels used by either rater."
    )
    per_class_agreement: Dict[str, PerClassAgreement] = Field(
        description="Agreement statistics for each label, keyed by label."
    )
