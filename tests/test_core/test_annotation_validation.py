"""Offline checks for `APIAnnotation` validation (no Confident AI calls)."""

import pytest
from pydantic import ValidationError

from deepeval.annotation.api import APIAnnotation, AnnotationType


@pytest.mark.parametrize(
    "targets",
    [
        {"traceUuid": "trace", "spanUuid": "span"},
        {"traceUuid": "trace", "threadId": "thread"},
        {"spanUuid": "span", "threadId": "thread"},
        {"traceUuid": "trace", "spanUuid": "span", "threadId": "thread"},
    ],
)
def test_rejects_more_than_one_target(targets):
    with pytest.raises(ValidationError, match="Only one of"):
        APIAnnotation(rating=1, **targets)


def test_rejects_no_target():
    with pytest.raises(ValidationError, match="must be provided"):
        APIAnnotation(rating=1)


@pytest.mark.parametrize(
    "target",
    [
        {"traceUuid": "trace"},
        {"spanUuid": "span"},
        {"threadId": "thread"},
    ],
)
def test_accepts_exactly_one_target(target):
    annotation = APIAnnotation(
        rating=1, type=AnnotationType.THUMBS_RATING, **target
    )
    body = annotation.model_dump(by_alias=True, exclude_none=True)
    sent_targets = {
        key: body[key]
        for key in ("traceUuid", "spanUuid", "threadId")
        if key in body
    }
    assert sent_targets == target
