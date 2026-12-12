from pydantic import BaseModel, Field, model_validator
from typing import Optional, List

from deepeval.dataset.golden import Golden, ConversationalGolden


def _prepare_goldens_copy(goldens):
    if goldens is None:
        return None
    prepared = []
    for golden in goldens:
        copy = golden.model_copy(deep=True)
        copy._prepare_for_api()
        prepared.append(copy)
    return prepared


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
