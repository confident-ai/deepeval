from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import Field, model_validator

from deepeval.confident.types import UNSET, ApiConfig, ApiModel, UserReference


class IngestionDataModel(str, Enum):
    TRACE = "TRACE"
    SPAN = "SPAN"
    THREAD = "THREAD"


class AssignmentStrategy(str, Enum):
    SINGLE_USER = "SINGLE_USER"
    ROUND_ROBIN = "ROUND_ROBIN"
    RANDOM = "RANDOM"


@dataclass
class AssignmentConfig(ApiConfig):
    """Who reviews what an ingestion task collects, and how it's shared out."""

    _api_names = {
        "strategy": "assignment_strategy",
        "reviewer_emails": "reviewer_emails",
    }

    strategy: Optional[AssignmentStrategy] = UNSET
    reviewer_emails: Optional[List[str]] = UNSET

    @classmethod
    def from_api_fields(cls, data: Dict[str, Any]) -> "AssignmentConfig":
        strategy = data.get("assignmentStrategy")
        return cls(
            strategy=AssignmentStrategy(strategy) if strategy else None,
            reviewer_emails=(
                [reviewer["email"] for reviewer in data["reviewers"]]
                if data.get("reviewers") is not None
                else UNSET
            ),
        )


class FilterOperator(str, Enum):
    AND = "AND"
    OR = "OR"


class Filter(ApiModel):
    category: str
    condition: str
    value: Optional[Union[str, float, List[str]]] = None
    key: Optional[str] = None


class FilterGroup(ApiModel):
    operator: FilterOperator
    filters: List[Filter]


class FilterSet(ApiModel):
    operator: FilterOperator
    groups: List[FilterGroup]


class IngestionTaskSummary(ApiModel):
    id: str
    name: str
    enabled: bool
    data_model: IngestionDataModel


class IngestionTask(ApiModel):
    id: str
    name: str
    description: Optional[str] = None
    enabled: bool
    sample_rate: Optional[float] = None
    data_model: IngestionDataModel
    filters: Optional[FilterSet] = None
    span_type: Optional[str] = None
    assignment_config: AssignmentConfig = Field(
        default_factory=AssignmentConfig
    )
    reviewers: List[UserReference] = []
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def collect_assignment_config(cls, data: Any) -> Any:
        return with_configs(data, assignment_config=AssignmentConfig)


def with_configs(data: Any, **configs: type) -> Any:
    """A response with each named config rebuilt from its flat fields, unless
    the caller passed the config itself."""
    if not isinstance(data, dict):
        return data
    return {
        **{
            name: config.from_api_fields(data)
            for name, config in configs.items()
        },
        **data,
    }
