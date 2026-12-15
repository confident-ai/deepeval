import asyncio
import json
from types import SimpleNamespace

import pytest

from deepeval.errors import DeepEvalError
from deepeval.models import GeminiAudioDecisionModel
from deepeval.models.llms import gemini_model
from deepeval.models.system_one.audio_verdict import (
    AUDIO_DECISION_SYSTEM_PROMPT,
    AudioVerdict,
)
from deepeval.models.system_one.schema import ChoiceQuestion, NoulQuestion
from tests.test_core.stubs import _make_fake_genai_module

# 50 text and 100 audio input tokens, 20 output, at gemini-3.8-flash prices.
ONE_REQUEST_COST = 50 * 0.75e-6 + 100 * 0.75e-6 + 20 * 3.75e-6


def _response(reply):
    return SimpleNamespace(
        text=reply,
        usage_metadata=SimpleNamespace(
            prompt_token_count=150,
            candidates_token_count=20,
            thoughts_token_count=None,
            prompt_tokens_details=[
                SimpleNamespace(modality="AUDIO", token_count=100)
            ],
        ),
    )


def _verdict(answer, confidence):
    return json.dumps({"answer": answer, "confidence": confidence})


def _fake_genai(replies):
    """A fake google.genai whose clients answer with `replies` in order and
    record every generate_content request."""
    requests = []
    replies = iter(replies)

    def generate_content(**request):
        requests.append(request)
        return _response(next(replies))

    async def a_generate_content(**request):
        return generate_content(**request)

    class _Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.models = SimpleNamespace(generate_content=generate_content)
            self.aio = SimpleNamespace(
                models=SimpleNamespace(generate_content=a_generate_content)
            )

    module = _make_fake_genai_module()
    module.Client = _Client
    module.types.Part = SimpleNamespace(
        from_bytes=lambda data, mime_type: {
            "data": data,
            "mime_type": mime_type,
        }
    )
    module.types.GenerateContentConfig = lambda **config: config
    return module, requests


@pytest.fixture
def genai(monkeypatch):
    def install(replies):
        module, requests = _fake_genai(replies)
        monkeypatch.setattr(
            gemini_model, "require_dependency", lambda *_, **__: module
        )
        return requests

    return install


def test_sends_the_clip_before_the_question_with_a_json_schema(genai):
    requests = genai([_verdict("yes", 0.9)])
    model = GeminiAudioDecisionModel(api_key="k")

    answers, cost = model.decide(
        b"RIFF-clip",
        {
            "event": NoulQuestion(
                instructions="Is a person speaking?",
                true="Someone talks",
                false="Only noise",
            )
        },
        "A phone call.",
    )

    (request,) = requests
    assert request["model"] == "gemini-3.8-flash"
    audio, prompt = request["contents"]
    assert audio == {"data": b"RIFF-clip", "mime_type": "audio/wav"}
    assert "A phone call." in prompt
    assert "Is a person speaking?" in prompt
    assert 'Answer "no" when: Only noise' in prompt
    config = request["config"]
    assert config["system_instruction"] == AUDIO_DECISION_SYSTEM_PROMPT
    assert config["response_mime_type"] == "application/json"
    assert config["response_schema"] is AudioVerdict
    assert answers.nouls["event"].probability == 0.9
    assert cost == pytest.approx(ONE_REQUEST_COST)
    assert model.get_model_name() == "Gemini gemini-3.8-flash"


def test_a_confident_no_is_a_low_probability_on_the_async_path(genai):
    requests = genai([_verdict("no", 0.8)])
    answers, _ = asyncio.run(
        GeminiAudioDecisionModel(
            model="gemini-3.1-pro-preview", api_key="k"
        ).a_decide(b"clip", {"event": NoulQuestion(instructions="Real?")})
    )
    assert answers.nouls["event"].probability == pytest.approx(0.2)
    assert requests[0]["model"] == "gemini-3.1-pro-preview"


def test_answers_several_questions_and_adds_their_costs(genai):
    genai([_verdict("yes", 0.6), _verdict("no", 1.0)])
    answers, cost = GeminiAudioDecisionModel(api_key="k").decide(
        b"clip",
        {
            "a": NoulQuestion(instructions="First?"),
            "b": NoulQuestion(instructions="Second?"),
        },
    )
    assert answers.nouls["a"].probability == 0.6
    assert answers.nouls["b"].probability == 0.0
    assert cost == pytest.approx(2 * ONE_REQUEST_COST)


def test_rejects_pick_one_questions(genai):
    requests = genai([])
    with pytest.raises(DeepEvalError, match="yes/no questions only"):
        GeminiAudioDecisionModel(api_key="k").decide(
            b"clip",
            {
                "pick": ChoiceQuestion(
                    instructions="Which?", options={"a": "", "b": ""}
                )
            },
        )
    assert requests == []
