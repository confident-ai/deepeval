from importlib import import_module
from typing import TYPE_CHECKING

from deepeval.contextvars import get_current_golden
from .expectations import Expectations

if TYPE_CHECKING:
    from .dataset import EvaluationDataset, list_datasets
    from .golden import (
        Golden,
        ConversationalGolden,
        Persona,
        BackgroundNoiseSettings,
        InterruptionBehavior,
    )
    from .api import (
        DatasetEvaluationRun,
        DatasetIngestionTask,
        DatasetIngestionTaskInput,
        DatasetSummary,
        GenerationMode,
    )
    from deepeval.confident.ingestion import (
        AssignmentStrategy,
        Filter,
        FilterGroup,
        FilterOperator,
        FilterSet,
        IngestionDataModel,
        IngestionTaskSummary,
    )

__all__ = [
    "Expectations",
    "EvaluationDataset",
    "list_datasets",
    "Golden",
    "ConversationalGolden",
    "Persona",
    "BackgroundNoiseSettings",
    "InterruptionBehavior",
    "DatasetEvaluationRun",
    "DatasetIngestionTask",
    "DatasetIngestionTaskInput",
    "DatasetSummary",
    "GenerationMode",
    "AssignmentStrategy",
    "Filter",
    "FilterGroup",
    "FilterOperator",
    "FilterSet",
    "IngestionDataModel",
    "IngestionTaskSummary",
    "get_current_golden",
]


def __getattr__(name: str):
    # Test cases import dataset.expectations while they are initializing.
    # Loading goldens or EvaluationDataset here eagerly would import those
    # partially initialized test cases again.
    if name in {"EvaluationDataset", "list_datasets"}:
        module = import_module(".dataset", __name__)
    elif name in {
        "Golden",
        "ConversationalGolden",
        "Persona",
        "BackgroundNoiseSettings",
        "InterruptionBehavior",
    }:
        module = import_module(".golden", __name__)
    elif name in {
        "DatasetEvaluationRun",
        "DatasetIngestionTask",
        "DatasetIngestionTaskInput",
        "DatasetSummary",
        "GenerationMode",
    }:
        module = import_module(".api", __name__)
    elif name in {
        "AssignmentStrategy",
        "Filter",
        "FilterGroup",
        "FilterOperator",
        "FilterSet",
        "IngestionDataModel",
        "IngestionTaskSummary",
    }:
        module = import_module("deepeval.confident.ingestion")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
