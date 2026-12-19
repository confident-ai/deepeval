import asyncio

from deepeval.annotation import a_send_annotation
from deepeval.annotation.api import AnnotationType
from deepeval.annotation import annotation as annotation_module


def test_a_send_annotation_positional_args_match_send_annotation(monkeypatch):
    """`a_send_annotation` must take the same positional arguments as
    `send_annotation`; `user_id` and `type` were in opposite order."""
    captured = {}

    class FakeApi:
        async def a_send_request(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(annotation_module, "Api", FakeApi)

    asyncio.run(
        a_send_annotation(
            5,
            "trace-uuid",
            None,
            None,
            None,
            None,
            "because",
            "user-1",
            AnnotationType.FIVE_STAR_RATING,
        )
    )

    body = captured["body"]
    assert body["userId"] == "user-1"
    assert body["type"] == AnnotationType.FIVE_STAR_RATING
