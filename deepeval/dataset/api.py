from enum import Enum
from pydantic import BaseModel, Field, model_validator
from typing import Any, Dict, Optional, List

from deepeval.confident.ingestion import (
    IngestionTask,
    IngestionTaskInput,
)
from deepeval.confident.types import ApiModel
from deepeval.dataset.golden import Golden, ConversationalGolden


class APIDataset(BaseModel):
    finalized: bool
    version: Optional[str] = None
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        for golden in self.goldens or []:
            golden._prepare_for_api()
        for golden in self.conversational_goldens or []:
            golden._prepare_for_api()
        return self


class APIQueueDataset(BaseModel):
    alias: str
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        for golden in self.goldens or []:
            golden._prepare_for_api()
        for golden in self.conversational_goldens or []:
            golden._prepare_for_api()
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


class DatasetSummary(ApiModel):
    id: str
    alias: str
    multi_turn: bool


class DatasetIngestionFields(ApiModel):
    max_goldens: Optional[int] = None
    input_transformer_id: Optional[str] = None
    output_transformer_id: Optional[str] = None
    turns_transformer_id: Optional[str] = None
    include_input: Optional[bool] = None
    include_actual_output: Optional[bool] = None
    include_expected_output: Optional[bool] = None
    include_retrieval_context: Optional[bool] = None
    include_context: Optional[bool] = None
    include_tools_called: Optional[bool] = None
    include_expected_tools: Optional[bool] = None
    include_turns: Optional[bool] = None
    include_user_description: Optional[bool] = None
    user_description: Optional[str] = None
    persona_id: Optional[str] = None
    journey_id: Optional[str] = None
    interruption_min_turns: Optional[int] = None
    interruption_max_turns: Optional[int] = None
    interruption_overlap: Optional[str] = None
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None


class DatasetIngestionTaskInput(DatasetIngestionFields, IngestionTaskInput):
    pass


class DatasetIngestionTask(DatasetIngestionFields, IngestionTask):
    pass


class GenerationMode(str, Enum):
    AI_CONNECTION = "AI_CONNECTION"
    PROMPT = "PROMPT"
    VOICE_CONNECTION = "VOICE_CONNECTION"


class RunDatasetEvaluationInput(ApiModel):
    evaluator_collection: Optional[str] = None
    trace_evaluator_collection: Optional[str] = None
    identifier: Optional[str] = None
    version: Optional[str] = None
    ai_connection_id: Optional[str] = None
    voice_connection_id: Optional[str] = None
    prompt_alias: Optional[str] = None
    prompt_commit: Optional[str] = None
    generation_mode: Optional[GenerationMode] = None
    variables_mapping: Optional[Dict[str, str]] = None
    include_simulation: Optional[bool] = None
    max_concurrent_generation: Optional[int] = None
    generation_timeout: Optional[int] = None
    num_generations: Optional[int] = None
    mcp_server_ids: Optional[List[str]] = None


class DatasetEvaluationRun(ApiModel):
    id: str
    test_case_count: int
