import sys
from collections import defaultdict
from unittest.mock import MagicMock

import pytest

from deepeval.metrics import ragas
from deepeval.test_case import LLMTestCase, RetrievedContextData


@pytest.mark.parametrize(
    "metric_cls",
    [
        ragas.RAGASContextualPrecisionMetric,
        ragas.RAGASContextualRecallMetric,
        ragas.RAGASContextualEntitiesRecall,
        ragas.RAGASAnswerRelevancyMetric,
        ragas.RAGASFaithfulnessMetric,
    ],
)
def test_ragas_serializes_structured_contexts(monkeypatch, metric_cls):
    monkeypatch.setattr(ragas, "langchain_available", True)
    monkeypatch.setattr(ragas, "record_metric", MagicMock())
    backend = MagicMock(__version__="0.2.1")
    backend.evaluate.return_value = defaultdict(lambda: [1.0])
    monkeypatch.setitem(sys.modules, "ragas", backend)
    monkeypatch.setitem(sys.modules, "ragas.metrics", MagicMock())
    datasets = MagicMock()
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    case = LLMTestCase(
        input="question",
        actual_output="answer",
        expected_output="reference",
        retrieval_context=[
            "plain",
            RetrievedContextData(source="report", context="line 1\nline 2"),
        ],
    )
    metric_cls(model=object()).measure(case)
    data = datasets.Dataset.from_dict.call_args.args[0]
    assert data["contexts"] == [["plain", "report: line 1\nline 2"]]
    assert isinstance(case.retrieval_context[1], RetrievedContextData)
