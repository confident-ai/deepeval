from pydantic import BaseModel, Field, model_validator
from typing import Optional, List

from deepeval.dataset.golden import Golden, ConversationalGolden


def copy_golden_for_api(golden):
    """Return a copy of a golden that ``_prepare_for_api`` can change freely.

    The preparation drops the name and retrieval context sources, which must
    stay on the user's own golden. It reassigns those fields rather than
    editing them in place, so a shallow copy (plus copies of the turns it
    edits) is enough, and fields such as a live judge model in
    ``expectations`` are shared rather than deep-copied.
    """
    copy = golden.model_copy()
    if getattr(copy, "turns", None):
        copy.turns = [turn.model_copy() for turn in copy.turns]
    return copy


def _prepare_copies_for_api(api_dataset) -> None:
    if api_dataset.goldens:
        api_dataset.goldens = [
            copy_golden_for_api(golden) for golden in api_dataset.goldens
        ]
    if api_dataset.conversational_goldens:
        api_dataset.conversational_goldens = [
            copy_golden_for_api(golden)
            for golden in api_dataset.conversational_goldens
        ]
    for golden in api_dataset.goldens or []:
        golden._prepare_for_api()
    for golden in api_dataset.conversational_goldens or []:
        golden._prepare_for_api()


class APIDataset(BaseModel):
    finalized: bool
    version: Optional[str] = None
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        _prepare_copies_for_api(self)
        return self


class APIQueueDataset(BaseModel):
    alias: str
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        _prepare_copies_for_api(self)
        return self


class DatasetHttpResponse(BaseModel):
    id: str
    version: Optional[str] = None
    goldens: Optional[List[Golden]] = Field(None, alias="goldens")
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )


class DatasetVersion(BaseModel):
    id: str
    version: str
    created_at: Optional[str] = Field(None, alias="createdAt")


class DatasetVersionsHttpResponse(BaseModel):
    versions: List[DatasetVersion]


class CreateDatasetVersionHttpResponse(BaseModel):
    id: str
    version: str
