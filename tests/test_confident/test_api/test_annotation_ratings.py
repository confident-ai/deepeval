import pytest

import deepeval.annotation as annotation
from deepeval.annotation import AnnotationFieldType
from tests.test_confident.test_api.helpers import install_fake_api


@pytest.mark.parametrize(
    "field_type, value",
    [
        (AnnotationFieldType.THUMBS_RATING, 2),
        (AnnotationFieldType.THUMBS_RATING, -1),
        (AnnotationFieldType.THUMBS_RATING, 0.0),
        (AnnotationFieldType.THUMBS_RATING, 1.0),
        (AnnotationFieldType.FIVE_STAR_RATING, True),
        (AnnotationFieldType.FIVE_STAR_RATING, 1.0),
        (AnnotationFieldType.FIVE_STAR_RATING, 0),
        (AnnotationFieldType.FIVE_STAR_RATING, 6),
        (AnnotationFieldType.FIVE_STAR_RATING, "bad"),
    ],
)
def test_invalid_rating_value_is_rejected_before_sending(
    monkeypatch, field_type, value
):
    server = install_fake_api(monkeypatch)
    server.route("POST", "/v2/annotations", {"id": "a1"})

    with pytest.raises(ValueError, match="rating must be"):
        annotation.send_annotation(
            trace_uuid="trace", field_type=field_type, value=value
        )

    assert server.calls == []


@pytest.mark.parametrize(
    "field_type, value",
    [
        (AnnotationFieldType.THUMBS_RATING, False),
        (AnnotationFieldType.THUMBS_RATING, True),
        (AnnotationFieldType.THUMBS_RATING, 0),
        (AnnotationFieldType.THUMBS_RATING, 1),
        (AnnotationFieldType.FLOAT, 1.0),
        (AnnotationFieldType.FIVE_STAR_RATING, 1),
        (AnnotationFieldType.FIVE_STAR_RATING, 5),
        (AnnotationFieldType.NUMBER, 6),
    ],
)
async def test_valid_values_keep_their_field_type(
    monkeypatch, field_type, value
):
    server = install_fake_api(monkeypatch)
    server.route("POST", "/v2/annotations", {"id": "a1"})

    await annotation.a_send_annotation(
        trace_uuid="trace", field_type=field_type, value=value
    )

    assert server.calls[-1]["json"] == {
        "traceUuid": "trace",
        "fieldType": field_type.value,
        "value": value,
    }
