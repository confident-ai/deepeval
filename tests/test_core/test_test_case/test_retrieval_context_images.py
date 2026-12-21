import pytest

from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MLLMImage,
    RetrievedContextData,
    Turn,
)
from deepeval.test_case.api import create_api_test_case


@pytest.mark.parametrize("conversational", [False, True])
def test_api_case_preserves_media_in_structured_retrieval_context(
    conversational,
):
    screenshot = MLLMImage(url="https://example.org/screen.png")
    manual = MLLMImage(url="https://example.org/manual.pdf")
    context = [
        f"Screen: {screenshot}",
        RetrievedContextData(source="guide", context=f"Instructions: {manual}"),
    ]
    if conversational:
        case = ConversationalTestCase(
            turns=[
                Turn(role="user", content="Which button?"),
                Turn(
                    role="assistant", content="Save", retrieval_context=context
                ),
            ]
        )
    else:
        case = LLMTestCase(
            input="Which button?",
            actual_output="Save",
            retrieval_context=context,
        )

    assert case.multimodal is True
    api_case = create_api_test_case(case, index=0)
    assert api_case.images_mapping[screenshot._id].url == screenshot.url
    assert api_case.images_mapping[manual._id].url == manual.url
