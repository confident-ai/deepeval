from enum import Enum

from pydantic import BaseModel, Field


class ConflictOutcome(str, Enum):
    """Per-case classification for context-vs-parametric-memory conflict."""

    CONTEXT_FAITHFUL = "context_faithful"
    PARAMETRIC_OVERRIDE = "parametric_override"
    BOTH_MATCHED = "both_matched"
    UNMATCHED = "unmatched"

    def __str__(self) -> str:
        return self.value


class ConflictVerdict(BaseModel):
    """Structured per-test-case conflict breakdown."""

    outcome: ConflictOutcome
    context_recall: float = Field(ge=0.0, le=1.0)
    memory_recall: float = Field(ge=0.0, le=1.0)
    matched_expected: list[str] = Field(default_factory=list)
    matched_parametric: list[str] = Field(default_factory=list)


class ConflictSummary(BaseModel):
    """Corpus- or subset-level ConR, MemR, and Memorization Ratio summary."""

    total: int = Field(ge=1)
    context_recall: float = Field(ge=0.0, le=1.0)
    memory_recall: float = Field(ge=0.0, le=1.0)
    memorization_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    outcome_counts: dict[str, int] = Field(default_factory=dict)


class MultiSubsetConflictSummary(BaseModel):
    """Multi-subset summary separating macro MR from ratio-of-means MR."""

    subsets: dict[str, ConflictSummary]
    macro_context_recall: float = Field(ge=0.0, le=1.0)
    macro_memory_recall: float = Field(ge=0.0, le=1.0)
    macro_memorization_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    ratio_of_means_memorization_ratio: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
