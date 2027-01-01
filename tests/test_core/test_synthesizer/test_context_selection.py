from string import ascii_uppercase
from unittest.mock import Mock, call

import pytest

from deepeval.models.base_model import (
    DeepEvalBaseEmbeddingModel,
    DeepEvalBaseLLM,
)
from deepeval.synthesizer.chunking import context_generator


@pytest.mark.parametrize(
    "qualities, retries, selected, advances",
    [
        pytest.param([0.8, 0.4, 0.1], 3, "A", [1, 1, 1], id="best-first"),
        pytest.param([0.1, 0.8, 0.4], 3, "B", [1, 1, 1], id="best-middle"),
        pytest.param([0.1, 0.4, 0.8], 3, "C", [1, 1, 1], id="best-last"),
        pytest.param([0.95, 0.4, 0.1], 3, "A", [3], id="immediate-pass"),
        pytest.param([0.8, 0.95, 0.1], 3, "B", [1, 2], id="later-pass"),
        pytest.param([0.0], 1, "A", [1], id="single-attempt"),
        pytest.param([0.4, 0.4], 2, "B", [1, 1], id="tied-best"),
        pytest.param([0.9, 0.95], 2, "B", [1, 1], id="strict-threshold"),
        pytest.param([0.1, 0.8], 3, "AB", [3, 3], id="insufficient-chunks"),
        pytest.param(
            [0.8, 0.1, 0.2, 0.6], 2, "AD", [1, 1, 1, 1], id="two-groups"
        ),
        pytest.param(
            [0.8, 0.95, 0.4, 0.2, 0.1, 0.0],
            3,
            "BC",
            [1, 2, 1, 1, 1],
            id="reset-after-pass",
        ),
    ],
)
def test_sync_chunk_selection(
    monkeypatch, qualities, retries, selected, advances
):
    generator = context_generator.ContextGenerator(
        document_paths=["doc"],
        embedder=Mock(spec=DeepEvalBaseEmbeddingModel),
        model=Mock(spec=DeepEvalBaseLLM),
        max_retries=retries,
        filter_threshold=0.9,
    )
    scores = dict(zip(ascii_uppercase, qualities))
    collection = Mock()
    collection.count.return_value = len(scores)
    collection.get.side_effect = lambda ids: {
        "documents": [ascii_uppercase[int(i)] for i in ids]
    }
    monkeypatch.setattr(
        context_generator.random, "sample", lambda population, k: population[:k]
    )
    evaluate = Mock(side_effect=scores.__getitem__)
    monkeypatch.setattr(generator, "evaluate_chunk", evaluate)
    progress = Mock()
    monkeypatch.setattr(context_generator, "update_pbar", progress)

    chunks, values = generator._get_n_random_chunks_per_source_file(
        "doc", len(selected), {"doc": collection}
    )

    assert chunks == list(selected)
    assert values == [scores[chunk] for chunk in selected]
    assert evaluate.call_args_list == [
        call(c) for c in ascii_uppercase[: len(advances)]
    ]
    assert [
        c.kwargs.get("advance", 1) for c in progress.call_args_list
    ] == advances
    assert generator.not_enough_chunks == (
        len(scores) < len(selected) * retries
    )
