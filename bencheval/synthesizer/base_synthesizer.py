from typing import Optional, Union

from bencheval.models.base_model import (
    BenchEvalBaseLLM,
    BenchEvalBaseEmbeddingModel,
)


class BaseSynthesizer:
    synthesizer_model: Optional[str] = None
    embedding_model: Optional[str] = None

    @property
    def model(self) -> float:
        return self._model

    @model.setter
    def model(self, model: Optional[Union[str, BenchEvalBaseLLM]] = None):
        self._model = model

    @property
    def embedder(self) -> float:
        return self._embedder

    @embedder.setter
    def embedder(
        self, embedder: Optional[Union[str, BenchEvalBaseEmbeddingModel]] = None
    ):
        self._embedder = embedder
