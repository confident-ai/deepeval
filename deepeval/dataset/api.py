from dataclasses import dataclass
from enum import Enum
from pydantic import BaseModel, Field, model_validator
from pydantic.alias_generators import to_camel
from typing import Any, Dict, Optional, List

from deepeval.confident.ingestion import IngestionTask, with_configs
from deepeval.confident.types import NULL, UNSET, ApiConfig, ApiModel
from deepeval.dataset.golden import (
    ConversationalGolden,
    Golden,
    InterruptionBehavior,
    prepared_for_api,
)


class APIDataset(BaseModel):
    finalized: bool
    version: Optional[str] = None
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        if self.goldens:
            self.goldens = [prepared_for_api(golden) for golden in self.goldens]
        if self.conversational_goldens:
            self.conversational_goldens = [
                prepared_for_api(golden)
                for golden in self.conversational_goldens
            ]
        return self


class APIQueueDataset(BaseModel):
    alias: str
    goldens: Optional[List[Golden]] = Field(None)
    conversational_goldens: Optional[List[ConversationalGolden]] = Field(
        None, alias="conversationalGoldens"
    )

    @model_validator(mode="after")
    def prepare_goldens_for_api(self):
        if self.goldens:
            self.goldens = [prepared_for_api(golden) for golden in self.goldens]
        if self.conversational_goldens:
            self.conversational_goldens = [
                prepared_for_api(golden)
                for golden in self.conversational_goldens
            ]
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


class GoldenField(str, Enum):
    INPUT = "input"
    ACTUAL_OUTPUT = "actual_output"
    EXPECTED_OUTPUT = "expected_output"
    RETRIEVAL_CONTEXT = "retrieval_context"
    CONTEXT = "context"
    TOOLS_CALLED = "tools_called"
    EXPECTED_TOOLS = "expected_tools"
    TURNS = "turns"
    USER_DESCRIPTION = "user_description"


def _include_flag(field: GoldenField) -> str:
    return f"include_{field.value}"


def golden_field_flags(
    include: Optional[List[GoldenField]],
) -> Dict[str, bool]:
    """The API's per-field include flags for an `include` list: every listed
    field on and every other field off, so the list is exactly what's kept.
    No list sends no flags, leaving the server's defaults or current values."""
    if include is None or include is UNSET:
        return {}
    included = {GoldenField(field) for field in include}
    return {_include_flag(field): field in included for field in GoldenField}


@dataclass
class GoldenConfig(ApiConfig):
    """What every golden an ingestion task creates starts with."""

    _api_names = {
        "tags": "tags",
        "metadata": "metadata",
        "user_description": "user_description",
        "persona_id": "persona_id",
        "journey_id": "journey_id",
    }

    _clearable = frozenset(
        {"metadata", "user_description", "persona_id", "journey_id"}
    )

    tags: Optional[List[str]] = UNSET
    metadata: Optional[Dict[str, Any]] = UNSET
    user_description: Optional[str] = UNSET
    persona_id: Optional[str] = UNSET
    journey_id: Optional[str] = UNSET
    interruption: Optional[InterruptionBehavior] = UNSET

    def to_api_fields(self) -> Dict[str, Any]:
        fields = super().to_api_fields()
        if self.interruption is None:
            fields["interruption_min_turns"] = NULL
            fields["interruption_max_turns"] = NULL
            fields["interruption_overlap"] = NULL
        elif self.interruption is not UNSET:
            fewest, most = self.interruption.every
            fields["interruption_min_turns"] = fewest
            fields["interruption_max_turns"] = most
            fields["interruption_overlap"] = self.interruption.overlap.upper()
        return fields

    @classmethod
    def from_api_fields(cls, data: Dict[str, Any]) -> "GoldenConfig":
        config = super().from_api_fields(data)
        if "interruptionMinTurns" not in data:
            return config
        fewest = data.get("interruptionMinTurns")
        most = data.get("interruptionMaxTurns")
        config.interruption = None
        if fewest is not None or most is not None:
            overlap = data.get("interruptionOverlap") or "ADAPTIVE"
            config.interruption = InterruptionBehavior(
                every=(fewest or most, most or fewest),
                overlap=overlap.lower(),
            )
        return config


@dataclass
class TransformerConfig(ApiConfig):
    """Transformers that reshape traced data before it becomes a golden."""

    _api_names = {
        "input_id": "input_transformer_id",
        "output_id": "output_transformer_id",
        "turns_id": "turns_transformer_id",
    }

    _clearable = frozenset({"input_id", "output_id", "turns_id"})

    input_id: Optional[str] = UNSET
    output_id: Optional[str] = UNSET
    turns_id: Optional[str] = UNSET


@dataclass
class GenerationConfig(ApiConfig):
    """How a dataset run generates outputs before evaluating them."""

    _api_names = {
        "max_concurrent": "max_concurrent_generation",
        "timeout": "generation_timeout",
        "num_generations": "num_generations",
    }

    max_concurrent: Optional[int] = UNSET
    timeout: Optional[int] = UNSET
    num_generations: Optional[int] = UNSET


class DatasetIngestionTask(IngestionTask):
    max_goldens: Optional[int] = None
    include: List[GoldenField] = []
    golden_config: GoldenConfig = Field(default_factory=GoldenConfig)
    transformer_config: TransformerConfig = Field(
        default_factory=TransformerConfig
    )

    @model_validator(mode="before")
    @classmethod
    def collect_settings(cls, data: Any) -> Any:
        data = with_configs(
            data,
            golden_config=GoldenConfig,
            transformer_config=TransformerConfig,
        )
        if not isinstance(data, dict) or "include" in data:
            return data
        return {
            **data,
            "include": [
                field
                for field in GoldenField
                if data.get(to_camel(_include_flag(field)))
            ],
        }


class DatasetEvaluationRun(ApiModel):
    id: str
    test_case_count: int
