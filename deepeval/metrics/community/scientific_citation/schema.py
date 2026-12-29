from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class CitationStatus(str, Enum):
    VERIFIED = "verified"
    MISMATCH = "mismatch"
    NOT_FOUND = "not_found"
    UNVERIFIED = "unverified"

    def __str__(self) -> str:
        return self.value


class CitationEntry(BaseModel):
    key: str
    doi: str = ""
    title: str = ""
    first_author: str = ""
    year: Optional[int] = None


class BibliographicRecord(BaseModel):
    source: str
    doi: str = ""
    title: str = ""
    first_author: str = ""
    years: List[int] = Field(default_factory=list)


class CitationFieldScores(BaseModel):
    title: Optional[float] = None
    first_author: Optional[bool] = None
    year: Optional[bool] = None


class CitationCheckResult(BaseModel):
    key: str
    status: CitationStatus
    doi: Optional[str] = None
    title: Optional[str] = None
    matched: Optional[BibliographicRecord] = None
    scores: Optional[CitationFieldScores] = None
    notes: List[str] = Field(default_factory=list)
