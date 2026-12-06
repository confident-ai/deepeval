from bencheval.models.base_model import BenchEvalBaseLLM
from abc import ABC, abstractmethod
from typing import List, TypeVar, Generic, List, Optional
from pydantic import BaseModel

from bencheval.dataset import Golden


class BenchEvalBaseBenchmarkResult(BaseModel):
    overall_accuracy: float


T = TypeVar("T")


class BenchEvalBaseBenchmark(ABC, Generic[T]):
    def __init__(self, dataset: Optional["Dataset"] = None):
        from datasets import Dataset

        self.tasks: List[T] = []
        self.dataset = dataset

    @abstractmethod
    def load_benchmark_dataset(self, *args, **kwargs) -> List[Golden]:
        """Load the benchmark dataset and initialize tasks."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self, model: BenchEvalBaseLLM, *args, **kwargs
    ) -> BenchEvalBaseBenchmarkResult:
        raise NotImplementedError
