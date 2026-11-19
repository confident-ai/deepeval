import json

import httpx
import pytest

from deepeval._version import __version__
from deepeval.config.settings import reset_settings
from deepeval.errors import DeepEvalError
from deepeval.models import NaceModel
from deepeval.models.system_one import NoulQuestion

QUESTIONS = {"q": NoulQuestion(instructions="Is the output relevant?")}


def _drex(requests, answers):
    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "answers": answers,
                "usage": {"input_tokens": 1000, "output_tokens": 10},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_decides_through_nace_with_attribution():
    requests = []
    answers = [{"type": "predicate", "name": "q", "probability": 0.9}]
    model = NaceModel(api_key="nace-key", http_client=_drex(requests, answers))

    result, cost = model.decide("x", QUESTIONS)

    request = requests[0]
    assert str(request.url) == "https://console.nace.ai/v1/decisions"
    assert request.headers["authorization"] == "Bearer nace-key"
    assert request.headers["x-nace-client"] == f"deepeval/{__version__}"
    assert request.headers["user-agent"] == f"deepeval/{__version__}"
    assert json.loads(request.content)["model"] == "drex-max-v1.2"
    assert result.nouls["q"].probability == 0.9
    assert cost == pytest.approx(1000 * 0.04 / 1e6)
    assert model.get_model_name() == "drex-max-v1.2 (Nace)"


@pytest.mark.parametrize(
    "name, price",
    [
        ("drex-max-v1.2", 0.04),
        ("drex-max-finance", 0.03),
        # Retired ids and aliases are billed as drex-max-v1.2.
        ("drex-v2.0", 0.04),
    ],
)
def test_cost_follows_the_drex_model(name, price):
    model = NaceModel(model=name, api_key="nace-key")
    assert model.calculate_cost(1000, 10) == pytest.approx(1000 * price / 1e6)


def test_errors_name_the_drex_model():
    refused = [{"type": "refusal", "name": "q"}]
    model = NaceModel(api_key="nace-key", http_client=_drex([], refused))

    with pytest.raises(DeepEvalError, match=r"drex-max-v1.2 \(Nace\) refused"):
        model.decide("x", QUESTIONS)


def test_never_sends_the_openai_key(monkeypatch):
    monkeypatch.delenv("NACE_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    reset_settings(reload_dotenv=False)
    with pytest.raises(DeepEvalError, match="NACE_API_KEY"):
        NaceModel()

    monkeypatch.setenv("NACE_API_KEY", "nace-key")
    reset_settings(reload_dotenv=False)
    assert NaceModel().load_model().api_key == "nace-key"
