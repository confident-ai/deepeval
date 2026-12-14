from pydantic import BaseModel, Field, model_validator
from typing import Optional, List

from deepeval.dataset.golden import Golden, ConversationalGolden


def _clone_golden_for_api(golden):
    turns = getattr(golden, "turns", None)
    if turns is not None:
        cloned = golden.model_copy(
            deep=False,
            update={"turns": [turn.model_copy(deep=False) for turn in turns]},
        )
    else:
        cloned = golden.model_copy(deep=False)
    cloned._prepare_for_api()
    return cloned


def _prepare_goldens_copy(goldens):
    if goldens is None:
        return None
    return [_clone_golden_for_api(golden) for golden in goldens]


class APIDataset(BaseModel):
    finalized: bool
    version: Optional[str] = None
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        self.goldens = _prepare_goldens_copy(self.goldens)
        self.conversational_goldens = _prepare_goldens_copy(
            self.conversational_goldens
        )
        return self


class APIQueueDataset(BaseModel):
    alias: str
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        self.goldens = _prepare_goldens_copy(self.goldens)
        self.conversational_goldens = _prepare_goldens_copy(
            self.conversational_goldens
        )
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
