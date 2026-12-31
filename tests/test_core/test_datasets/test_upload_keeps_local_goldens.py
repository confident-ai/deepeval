"""Uploading goldens must not strip the caller's own golden objects."""

from unittest import mock

from deepeval.dataset import (
    ConversationalGolden,
    EvaluationDataset,
    Expectations,
    Golden,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import RetrievedContextData, Turn


def _dataset():
    golden = Golden(
        input="q",
        name="case-1",
        retrieval_context=[
            RetrievedContextData(source="doc.pdf", context="ctx")
        ],
    )
    return EvaluationDataset(goldens=[golden])


def _pushed_body(api):
    return api.return_value.send_request.call_args.kwargs["body"]


def test_push_keeps_the_local_goldens_intact():
    dataset = _dataset()
    with mock.patch("deepeval.dataset.dataset.Api") as api:
        api.return_value.send_request.return_value = (None, None)
        dataset.push("my-dataset")
        body = _pushed_body(api)

    assert body["goldens"][0].get("name") is None
    assert body["goldens"][0]["retrievalContext"] == ["ctx"]

    assert dataset.goldens[0].name == "case-1"
    assert dataset.goldens[0].retrieval_context == [
        RetrievedContextData(source="doc.pdf", context="ctx")
    ]


def test_queue_keeps_the_local_goldens_intact():
    dataset = _dataset()
    with mock.patch("deepeval.dataset.dataset.Api") as api:
        api.return_value.send_request.return_value = (None, None)
        dataset.queue("my-dataset", dataset.goldens, print_response=False)
        body = _pushed_body(api)

    assert body["goldens"][0]["retrievalContext"] == ["ctx"]
    assert dataset.goldens[0].name == "case-1"
    assert isinstance(
        dataset.goldens[0].retrieval_context[0], RetrievedContextData
    )


def test_update_golden_keeps_the_local_golden_intact():
    golden = Golden(
        id="golden-1",
        input="q",
        name="case-1",
        retrieval_context=[
            RetrievedContextData(source="doc.pdf", context="ctx")
        ],
    )
    dataset = EvaluationDataset(goldens=[golden])
    with mock.patch("deepeval.dataset.dataset.Api") as api:
        api.return_value.send_request.return_value = (None, None)
        dataset.update_golden(golden, alias="my-dataset")
        body = api.return_value.send_request.call_args.kwargs["body"]

    assert body["retrievalContext"] == ["ctx"]
    assert golden.name == "case-1"
    assert isinstance(golden.retrieval_context[0], RetrievedContextData)


def test_push_keeps_retrieval_context_sources_inside_turns():
    turn = Turn(
        role="assistant",
        content="ctx",
        retrieval_context=[
            RetrievedContextData(source="doc.pdf", context="ctx")
        ],
    )
    golden = ConversationalGolden(
        scenario="A conversation", name="case-2", turns=[turn]
    )
    dataset = EvaluationDataset(goldens=[golden])
    with mock.patch("deepeval.dataset.dataset.Api") as api:
        api.return_value.send_request.return_value = (None, None)
        dataset.push("my-dataset")
        body = _pushed_body(api)

    assert body["conversationalGoldens"][0]["turns"][0][
        "retrieval_context"
    ] == ["ctx"]
    assert golden.name == "case-2"
    assert isinstance(turn.retrieval_context[0], RetrievedContextData)


class _LiveJudge(DeepEvalBaseLLM):
    """Stands in for a judge model that owns a client a deep copy cannot copy."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot pickle '_thread.lock' object")

    def load_model(self):
        return self

    def get_model_name(self):
        return "live-judge"

    def generate(self, prompt, schema=None, **kwargs):
        raise NotImplementedError

    async def a_generate(self, prompt, schema=None, **kwargs):
        raise NotImplementedError


def test_push_does_not_copy_a_live_judge():
    judge = _LiveJudge()
    golden = Golden(input="q", expectations=Expectations(model=judge))
    dataset = EvaluationDataset(goldens=[golden])
    with mock.patch("deepeval.dataset.dataset.Api") as api:
        api.return_value.send_request.return_value = (None, None)
        dataset.push("my-dataset")

    assert golden.expectations.model is judge
