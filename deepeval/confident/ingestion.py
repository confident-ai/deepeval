from enum import Enum
from typing import List, Optional, Union

from deepeval.confident.types import ApiModel


class IngestionDataModel(str, Enum):
    TRACE = "TRACE"
    SPAN = "SPAN"
    THREAD = "THREAD"


class AssignmentStrategy(str, Enum):
    SINGLE_USER = "SINGLE_USER"
    ROUND_ROBIN = "ROUND_ROBIN"
    RANDOM = "RANDOM"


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


class UserReference(ApiModel):
    id: str
    email: str
    name: Optional[str] = None
    image: Optional[str] = None


class IngestionTaskSummary(ApiModel):
    id: str
    name: str
    enabled: bool
    data_model: IngestionDataModel


class IngestionTaskFields(ApiModel):
    name: Optional[str] = None
    description: Optional[str] = None
    enabled: Optional[bool] = None
    sample_rate: Optional[float] = None
    data_model: Optional[IngestionDataModel] = None
    filters: Optional[FilterSet] = None
    span_type: Optional[str] = None
    assignment_strategy: Optional[AssignmentStrategy] = None


class IngestionTaskInput(IngestionTaskFields):
    reviewer_emails: Optional[List[str]] = None

    def to_api_body(self) -> dict:
        return self.model_dump(by_alias=True, exclude_unset=True, mode="json")


class IngestionTask(IngestionTaskFields):
    id: str
    reviewers: List[UserReference] = []
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
