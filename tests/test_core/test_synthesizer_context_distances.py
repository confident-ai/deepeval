import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from deepeval.synthesizer.chunking.context_generator import ContextGenerator


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "documents, distances, threshold, context_size, expected",
    [
        (["seed", "near", "far"], [0.0, 0.2, 0.9], 0.5, 3, ["seed", "near"]),
        (["seed", "near", "far"], [0.0, 0.2, 0.9], 0.95, 3, ["seed"]),
        (["seed", "near", "far"], [0.0, 0.2, 0.9], 0.8, 3, ["seed"]),
        (
            ["seed", "near", "far"],
            [0.0, 0.2, 0.9],
            0.0,
            3,
            ["seed", "near", "far"],
        ),
        (["seed", "far"], [0.0, 0.9], 0.5, 2, ["seed"]),
        (["seed", "near", "far"], [0.0, 0.2, 0.9], 0.5, 1, ["seed"]),
        (
            ["seed", "near", "also-near"],
            [0.0, 0.2, 0.2],
            0.5,
            3,
            ["seed", "near", "also-near"],
        ),
    ],
)
def test_context_neighbors_use_their_own_distances(
    monkeypatch,
    async_mode,
    documents,
    distances,
    threshold,
    context_size,
    expected,
):
    generator = ContextGenerator.__new__(ContextGenerator)
    generator.context_number = 0
    generator.pbar_filling_contexts_ids = []
    monkeypatch.setattr(
        generator,
        "embedder",
        SimpleNamespace(
            embed_text=Mock(return_value=[1.0]),
            a_embed_text=AsyncMock(return_value=[1.0]),
        ),
        raising=False,
    )
    monkeypatch.setattr(
        generator,
        "_get_n_random_chunks_per_source_file",
        Mock(return_value=(["seed"], [0.8])),
    )
    monkeypatch.setattr(
        generator,
        "_a_get_n_random_chunks_per_source_file",
        AsyncMock(return_value=(["seed"], [0.8])),
    )
    query = Mock(
        return_value={"documents": [documents], "distances": [distances]}
    )
    kwargs: dict[str, Any] = dict(
        path="document",
        n_contexts_per_source_file=1,
        context_size=context_size,
        similarity_threshold=threshold,
        source_files_to_collections_map={
            "document": SimpleNamespace(query=query)
        },
    )
    if async_mode:
        contexts, scores = asyncio.run(
            generator._a_get_n_random_contexts_per_source_file(**kwargs)
        )
    else:
        contexts, scores = generator._generate_contexts_per_source_file(
            **kwargs
        )

    assert contexts == [expected]
    assert scores == [0.8]
    if context_size == 1:
        query.assert_not_called()
    else:
        query.assert_called_once_with([1.0], n_results=context_size)
