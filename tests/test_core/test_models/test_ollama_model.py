from unittest.mock import patch

from deepeval.config.settings import reset_settings
from deepeval.models.llms.ollama_model import OllamaModel
from tests.test_core.stubs import _RecordingClient, make_fake_ollama_module


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_model_uses_explicit_model_and_base_url_over_settings(
    mock_require_dep, settings
):
    """
    Explicit ctor `model` and `base_url` must override Settings-based
    defaults, and the underlying Ollama Client must be constructed with
    the explicit host.
    """
    # Fresh Settings instance
    reset_settings(reload_dotenv=False)

    # Seed Settings with default values that *should not* be used
    with settings.edit(persist=False):
        settings.OLLAMA_MODEL_NAME = "settings-model"
        settings.LOCAL_MODEL_BASE_URL = "http://settings-host:11434"

    # Set up fake ollama module returned by require_dependency
    fake_ollama = make_fake_ollama_module(_RecordingClient)
    mock_require_dep.return_value = fake_ollama

    # Instantiate with explicit overrides
    model = OllamaModel(
        model="ctor-model",
        base_url="http://ctor-host:11434",
    )

    # DeepEvalBaseLLM.__init__ calls load_model(), which should call Client(...)
    fake_ollama.Client.assert_called_once()
    _, kwargs = fake_ollama.Client.call_args

    # Client must see the ctor host, and model must be the ctor model
    assert kwargs.get("host") == "http://ctor-host:11434"
    assert model.name == "ctor-model"


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_model_defaults_model_and_base_url_from_settings(
    mock_require_dep, settings
):
    """
    When no ctor `model` or `base_url` is provided, OllamaModel should
    resolve both values from the Pydantic Settings object
    (OLLAMA_MODEL_NAME, LOCAL_MODEL_BASE_URL), and construct the Client
    with that host.
    """
    # Fresh Settings instance
    reset_settings(reload_dotenv=False)

    # Seed Settings with the values that should be used by default
    with settings.edit(persist=False):
        settings.OLLAMA_MODEL_NAME = "settings-model"
        settings.LOCAL_MODEL_BASE_URL = "http://settings-host:11434"

    # Set up fake ollama module returned by require_dependency
    fake_ollama = make_fake_ollama_module(_RecordingClient)
    mock_require_dep.return_value = fake_ollama

    # No ctor overrides: everything should come from Settings
    model = OllamaModel()

    # DeepEvalBaseLLM.__init__ calls load_model(), which should call Client(...)
    fake_ollama.Client.assert_called_once()
    _, kwargs = fake_ollama.Client.call_args

    # Model name and host must match the Settings values (ignoring trailing slash normalization)
    assert model.name == "settings-model"
    host = kwargs.get("host")
    assert host is not None
    assert host.rstrip("/") == "http://settings-host:11434"


########################################
# Cost behavior: Ollama always returns 0
########################################


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_generate_returns_zero_cost(mock_require_dep, settings):
    from unittest.mock import MagicMock
    from types import SimpleNamespace

    reset_settings(reload_dotenv=False)

    with settings.edit(persist=False):
        settings.OLLAMA_MODEL_NAME = "llama3"
        settings.LOCAL_MODEL_BASE_URL = "http://localhost:11434"

    fake_ollama = make_fake_ollama_module(_RecordingClient)
    mock_require_dep.return_value = fake_ollama

    model = OllamaModel(model="llama3")

    fake_chat_model = MagicMock()
    fake_response = SimpleNamespace(
        message=SimpleNamespace(content="test output")
    )
    fake_chat_model.chat.return_value = fake_response
    model.load_model = lambda **kwargs: fake_chat_model

    output, cost = model.generate("test prompt")
    assert cost == 0
    assert output == "test output"


def _ollama_model_with_response(mock_require_dep, settings, response):
    from unittest.mock import AsyncMock, MagicMock

    reset_settings(reload_dotenv=False)
    with settings.edit(persist=False):
        settings.LOCAL_MODEL_BASE_URL = "http://localhost:11434"
    mock_require_dep.return_value = make_fake_ollama_module(_RecordingClient)

    model = OllamaModel(model="llama3")
    sync_client = MagicMock()
    sync_client.chat.return_value = response
    async_client = MagicMock()
    async_client.chat = AsyncMock(return_value=response)
    model.load_model = lambda async_mode=False: (
        async_client if async_mode else sync_client
    )
    return model


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_generate_cost_carries_token_counts(mock_require_dep, settings):
    from types import SimpleNamespace

    response = SimpleNamespace(
        message=SimpleNamespace(content="test output"),
        prompt_eval_count=120,
        eval_count=30,
    )
    model = _ollama_model_with_response(mock_require_dep, settings, response)

    output, cost = model.generate("test prompt")

    assert output == "test output"
    assert cost == 0
    assert (cost.input_tokens, cost.output_tokens) == (120, 30)


@patch("deepeval.models.llms.ollama_model.require_dependency")
async def test_ollama_a_generate_cost_carries_token_counts(
    mock_require_dep, settings
):
    from types import SimpleNamespace

    response = SimpleNamespace(
        message=SimpleNamespace(content="test output"),
        prompt_eval_count=120,
        eval_count=30,
    )
    model = _ollama_model_with_response(mock_require_dep, settings, response)

    output, cost = await model.a_generate("test prompt")

    assert output == "test output"
    assert cost == 0
    assert (cost.input_tokens, cost.output_tokens) == (120, 30)


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_generate_leaves_unreported_token_counts_unknown(
    mock_require_dep, settings
):
    from types import SimpleNamespace

    # Ollama leaves prompt_eval_count out when the whole prompt was cached.
    response = SimpleNamespace(
        message=SimpleNamespace(content="test output"),
        prompt_eval_count=None,
        eval_count=30,
    )
    model = _ollama_model_with_response(mock_require_dep, settings, response)

    _, cost = model.generate("test prompt")

    assert cost == 0
    assert (cost.input_tokens, cost.output_tokens) == (None, 30)


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_metric_with_ollama_judge_records_token_counts(
    mock_require_dep, settings
):
    from types import SimpleNamespace

    from pydantic import BaseModel

    from deepeval.metrics import BaseMetric
    from deepeval.metrics.utils import generate_with_schema_and_extract

    class Verdict(BaseModel):
        verdict: str

    class _Metric(BaseMetric):
        def measure(self, test_case, *args, **kwargs):
            return 0.0

        async def a_measure(self, test_case, *args, **kwargs):
            return 0.0

        def is_successful(self):
            return True

    response = SimpleNamespace(
        message=SimpleNamespace(content='{"verdict": "yes"}'),
        prompt_eval_count=120,
        eval_count=30,
    )
    model = _ollama_model_with_response(mock_require_dep, settings, response)
    metric = _Metric()
    metric.model, metric.using_native_model = model, True
    metric.evaluation_cost, metric.input_tokens, metric.output_tokens = 0, 0, 0

    for _ in range(2):
        generate_with_schema_and_extract(
            metric,
            "prompt",
            Verdict,
            extract_schema=lambda s: s.verdict,
            extract_json=lambda d: d["verdict"],
        )

    assert metric.evaluation_cost == 0
    assert (metric.input_tokens, metric.output_tokens) == (240, 60)
