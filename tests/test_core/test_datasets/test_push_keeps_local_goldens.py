from unittest import mock

import pytest

from deepeval.dataset import ConversationalGolden, EvaluationDataset, Golden
from deepeval.test_case import RetrievedContextData, Turn


def _golden():
    return Golden(
        input="q",
        name="case-1",
        retrieval_context=[
            RetrievedContextData(source="doc.pdf", context="ctx")
        ],
    )


def _convo_golden():
    return ConversationalGolden(
        scenario="s",
        name="convo-1",
        turns=[
            Turn(
                role="assistant",
                content="a",
                retrieval_context=[
                    RetrievedContextData(source="doc.pdf", context="ctx")
                ],
            )
        ],
    )


@pytest.fixture
def api():
    with mock.patch("deepeval.dataset.dataset.Api") as api_cls:
        api_cls.return_value.send_request.return_value = (None, None)
        yield api_cls.return_value


def _assert_golden_intact(golden):
    assert golden.name == "case-1"
    assert golden.retrieval_context == [
        RetrievedContextData(source="doc.pdf", context="ctx")
    ]


def _assert_convo_golden_intact(golden):
    assert golden.name == "convo-1"
    assert golden.turns[0].retrieval_context == [
        RetrievedContextData(source="doc.pdf", context="ctx")
    ]


def test_push_does_not_modify_local_goldens(api):
    dataset = EvaluationDataset(goldens=[_golden()])

    dataset.push("my-dataset")

    body = api.send_request.call_args.kwargs["body"]
    assert body["goldens"][0] == {"input": "q", "retrievalContext": ["ctx"]}
    _assert_golden_intact(dataset.goldens[0])


def test_push_does_not_modify_local_conversational_goldens(api):
    dataset = EvaluationDataset(goldens=[_convo_golden()])

    dataset.push("my-dataset")

    body = api.send_request.call_args.kwargs["body"]
    sent = body["conversationalGoldens"][0]
    assert "name" not in sent
    assert sent["turns"][0]["retrieval_context"] == ["ctx"]
    _assert_convo_golden_intact(dataset.goldens[0])


def test_queue_does_not_modify_passed_goldens(api):
    golden = _golden()

    EvaluationDataset().queue("my-dataset", goldens=[golden])

    _assert_golden_intact(golden)


def test_update_golden_does_not_modify_passed_golden(api):
    golden = _golden()
    golden.id = "golden-id"

    EvaluationDataset().update_golden(golden, alias="my-dataset")

    body = api.send_request.call_args.kwargs["body"]
    assert "name" not in body
    assert body["retrievalContext"] == ["ctx"]
    _assert_golden_intact(golden)


def test_api_copy_shares_fields_it_does_not_change():
    # A golden can hold objects that can't be deep-copied, such as a live
    # judge model with an HTTP client; the copy must not try to copy them.
    from deepeval.dataset.api import copy_golden_for_api

    golden = _golden()
    golden.additional_metadata = {"client": object()}
    convo = _convo_golden()

    golden_copy = copy_golden_for_api(golden)
    convo_copy = copy_golden_for_api(convo)

    assert golden_copy is not golden
    assert golden_copy.additional_metadata is golden.additional_metadata
    assert convo_copy.turns is not convo.turns
    assert convo_copy.turns[0] is not convo.turns[0]
