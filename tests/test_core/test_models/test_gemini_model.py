import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, SecretStr

from deepeval.errors import DeepEvalError
from deepeval.models.llms.constants import GEMINI_MODELS_DATA
from deepeval.models.llms.gemini_model import GeminiModel
from deepeval.models.utils import EvaluationCost
from tests.test_core.stubs import _make_fake_genai_module

##########################
# Test Secret Management #
##########################


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_model_uses_explicit_key_over_settings_and_passes_plain_str(
    mock_require_dep,
    settings,
):
    """
    Explicit ctor `api_key` must override Settings.GOOGLE_API_KEY, and the
    underlying Client must see a plain string (not SecretStr).
    """
    # When GeminiModel calls require_dependency(...), return our fake module
    mock_require_dep.return_value = _make_fake_genai_module()

    # Seed env so Settings sees GOOGLE_API_KEY
    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "env-secret-key"

    # Settings should expose this as a SecretStr
    assert isinstance(settings.GOOGLE_API_KEY, SecretStr)

    # Construct with an explicit api_key – this must win over Settings
    model = GeminiModel(
        model="gemini-1.5-pro",
        api_key="ctor-secret-key",
    )

    # DeepEvalBaseLLM.__init__ stores the client on `model.model`
    client = model.model
    api_key = client.kwargs.get("api_key")

    # Client must see the ctor key, as a plain string
    assert isinstance(api_key, str)
    assert api_key == "ctor-secret-key"


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_model_defaults_key_from_settings_and_unwraps_secret(
    mock_require_dep,
    settings,
):
    """
    When no ctor `api_key` is provided, GeminiModel should pull the key
    from Settings.GOOGLE_API_KEY and unwrap it to a plain string for the
    underlying Client.
    """
    mock_require_dep.return_value = _make_fake_genai_module()

    # Seed env so Settings picks up GOOGLE_API_KEY
    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "env-secret-key"

    # Settings should expose this as a SecretStr
    assert isinstance(settings.GOOGLE_API_KEY, SecretStr)
    assert settings.GOOGLE_API_KEY.get_secret_value() == "env-secret-key"

    # No ctor api_key, it must come from Settings.GOOGLE_API_KEY
    model = GeminiModel(
        model="gemini-1.5-pro",
    )

    client = model.model
    api_key = client.kwargs.get("api_key")

    # Client must see the Settings key, as a plain string
    assert isinstance(api_key, str)
    assert api_key == "env-secret-key"


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_vertexai_allows_adc_when_no_service_account_key(
    mock_require_dep,
    settings,
):
    """
    Vertex AI mode should allow Application Default Credentials (ADC)

    With GOOGLE_GENAI_USE_VERTEXAI enabled and project/location set,
    GeminiModel should create a Vertex client even when no service account
    key is provided. In that case, credentials should be None and resolved via ADC.
    """
    fake_genai = _make_fake_genai_module()

    def _fake_require_dependency(name, *args, **kwargs):
        # ADC path should only need the genai module and not require oauth2
        # just to allow default creds.
        if name == "google.genai":
            return fake_genai
        raise AssertionError(f"Unexpected dependency requested: {name}")

    mock_require_dep.side_effect = _fake_require_dependency

    with settings.edit(persist=False):
        settings.GOOGLE_GENAI_USE_VERTEXAI = True
        settings.GOOGLE_CLOUD_PROJECT = "test-project"
        settings.GOOGLE_CLOUD_LOCATION = "us-central1"
        settings.GOOGLE_SERVICE_ACCOUNT_KEY = None

    model = GeminiModel(
        model="gemini-1.5-pro",
        project="test-project",
        location="us-central1",
        service_account_key=None,
    )

    client = model.model

    # assert that we are building a Vertex client rather than API-key mode
    assert client.kwargs.get("vertexai") is True
    assert client.kwargs.get("project") == "test-project"
    assert client.kwargs.get("location") == "us-central1"

    # credentials should be absent/None so the SDK resolves via ADC.
    assert client.kwargs.get("credentials") is None


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_model_use_vertexai_param_overrides_settings(
    mock_require_dep,
    settings,
):
    """
    Explicit ctor `use_vertexai` must override Settings.GOOGLE_GENAI_USE_VERTEXAI,
    including when explicitly set to False.
    """
    fake_genai = _make_fake_genai_module()

    def _fake_require_dependency(name, *args, **kwargs):
        if name == "google.genai":
            return fake_genai
        raise AssertionError(f"Unexpected dependency requested: {name}")

    mock_require_dep.side_effect = _fake_require_dependency

    # Case 1: settings says True, ctor forces False -> API-key client
    with settings.edit(persist=False):
        settings.GOOGLE_GENAI_USE_VERTEXAI = True
        settings.GOOGLE_API_KEY = "env-secret-key"
        # even if these are set, we should NOT use Vertex due to ctor override
        settings.GOOGLE_CLOUD_PROJECT = "test-project"
        settings.GOOGLE_CLOUD_LOCATION = "us-central1"

    model = GeminiModel(
        model="gemini-1.5-pro",
        use_vertexai=False,
    )
    client = model.model
    assert client.kwargs.get("vertexai") is False
    assert client.kwargs.get("api_key") == "env-secret-key"

    # Case 2: settings says False, ctor forces True -> Vertex client
    with settings.edit(persist=False):
        settings.GOOGLE_GENAI_USE_VERTEXAI = False
        settings.GOOGLE_CLOUD_PROJECT = "test-project"
        settings.GOOGLE_CLOUD_LOCATION = "us-central1"
        settings.GOOGLE_SERVICE_ACCOUNT_KEY = None

    model = GeminiModel(
        model="gemini-1.5-pro",
        use_vertexai=True,
        project="test-project",
        location="us-central1",
        service_account_key=None,
    )
    client = model.model
    assert client.kwargs.get("vertexai") is True
    assert client.kwargs.get("project") == "test-project"
    assert client.kwargs.get("location") == "us-central1"
    assert client.kwargs.get("credentials") is None


def test_gemini_model_use_vertexai_false_ignores_env_var_in_real_client(
    settings, monkeypatch
):
    """
    With the real google-genai Client, `use_vertexai=False` must give a
    Gemini API client even when GOOGLE_GENAI_USE_VERTEXAI=true is set in the
    environment (e.g. by the app under test), instead of Vertex AI express mode.
    """
    pytest.importorskip("google.genai")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")

    model = GeminiModel(
        model="gemini-1.5-pro", api_key="fake-key", use_vertexai=False
    )
    # `_api_client.vertexai` exists in google-genai 1.x and 2.x
    assert model.model._api_client.vertexai is False


#################################
# Cost behavior: token × price  #
#################################


def _build_gemini_model_with_fake_client(
    mock_require_dep, settings, fake_response, model_name="gemini-1.5-pro"
):
    """Wire a GeminiModel whose underlying client returns ``fake_response``."""
    fake_genai = _make_fake_genai_module()
    fake_genai.types.GenerateContentConfig = lambda **kwargs: kwargs

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_response

    def _fake_require_dependency(name, *args, **kwargs):
        if name == "google.genai":
            return fake_genai
        raise AssertionError(f"Unexpected dependency: {name}")

    mock_require_dep.side_effect = _fake_require_dependency

    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"

    model = GeminiModel(model=model_name)
    model.load_model = lambda *a, **kw: fake_client
    return model


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_generate_computes_cost_from_tokens_and_registry_prices(
    mock_require_dep, settings
):
    """
    With populated ``usage_metadata`` and a model present in the registry,
    ``generate`` must return an ``EvaluationCost`` whose float value equals
    ``input_tokens × input_price + output_tokens × output_price`` and whose
    ``input_tokens`` / ``output_tokens`` attrs reflect what the SDK reported.
    """
    fake_response = SimpleNamespace(
        text="Hello world",
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=500,
        ),
    )

    model = _build_gemini_model_with_fake_client(
        mock_require_dep, settings, fake_response, model_name="gemini-1.5-pro"
    )

    output, cost = model.generate("test prompt")

    registry = GEMINI_MODELS_DATA.get("gemini-1.5-pro")
    expected = 1000 * registry.input_price + 500 * registry.output_price

    assert output == "Hello world"
    assert isinstance(cost, EvaluationCost)
    assert cost == expected
    assert cost > 0  # guard against regressing back to the literal-zero bug
    assert cost.input_tokens == 1000
    assert cost.output_tokens == 500


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_3_models_keep_default_temperature(mock_require_dep, settings):
    fake_response = SimpleNamespace(text="hi", usage_metadata=None)
    model = _build_gemini_model_with_fake_client(
        mock_require_dep, settings, fake_response, model_name="gemini-3.8-flash"
    )
    client = model.load_model()

    model.generate("test prompt")

    config = client.models.generate_content.call_args.kwargs["config"]
    assert "temperature" not in config
    assert model.temperature == 1.0


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_3_models_send_an_explicit_temperature(
    mock_require_dep, settings
):
    fake_genai = _make_fake_genai_module()
    fake_genai.types.GenerateContentConfig = lambda **kwargs: kwargs
    mock_require_dep.return_value = fake_genai
    client = MagicMock()
    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"
        settings.TEMPERATURE = None

    model = GeminiModel(model="gemini-3.8-flash", temperature=0)
    model.load_model = lambda *a, **kw: client
    model.generate("test prompt")

    config = client.models.generate_content.call_args.kwargs["config"]
    assert config["temperature"] == 0.0
    assert model.temperature == 0.0


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_3_models_honor_temperature_setting(mock_require_dep, settings):
    fake_genai = _make_fake_genai_module()
    fake_genai.types.GenerateContentConfig = lambda **kwargs: kwargs
    mock_require_dep.return_value = fake_genai
    client = MagicMock()
    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"
        settings.TEMPERATURE = 0.3

    model = GeminiModel(model="gemini-3.8-flash")
    model.load_model = lambda *a, **kw: client
    model.generate("test prompt")

    config = client.models.generate_content.call_args.kwargs["config"]
    assert config["temperature"] == 0.3


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_2_models_still_send_temperature(mock_require_dep, settings):
    fake_response = SimpleNamespace(text="hi", usage_metadata=None)
    model = _build_gemini_model_with_fake_client(
        mock_require_dep, settings, fake_response, model_name="gemini-2.5-flash"
    )
    client = model.load_model()

    model.generate("test prompt")

    config = client.models.generate_content.call_args.kwargs["config"]
    assert config["temperature"] == 0.0


@pytest.mark.parametrize(
    "model_name, input_price, output_price",
    [
        ("gemini-3.8-flash", 0.75, 3.75),
        ("gemini-3.7-flash", 0.75, 3.75),
        ("gemini-3.6-flash", 0.75, 3.75),
        ("gemini-2.5-flash", 0.30, 2.50),
        ("gemini-2.5-flash-lite", 0.10, 0.40),
    ],
)
def test_gemini_prices_match_google_pricing_page(
    model_name, input_price, output_price
):
    assert model_name in GEMINI_MODELS_DATA
    model_data = GEMINI_MODELS_DATA.get(model_name)
    assert model_data.input_price == pytest.approx(input_price / 1e6)
    assert model_data.output_price == pytest.approx(output_price / 1e6)


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_generate_bills_thinking_tokens_as_output(
    mock_require_dep, settings
):
    fake_response = SimpleNamespace(
        text="Hello world",
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=500,
            thoughts_token_count=2000,
        ),
    )

    model = _build_gemini_model_with_fake_client(
        mock_require_dep, settings, fake_response, model_name="gemini-1.5-pro"
    )

    _, cost = model.generate("test prompt")

    registry = GEMINI_MODELS_DATA.get("gemini-1.5-pro")
    assert cost == pytest.approx(
        1000 * registry.input_price + 2500 * registry.output_price
    )
    assert cost.output_tokens == 2500


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_generate_returns_unknown_cost_when_usage_metadata_missing(
    mock_require_dep, settings
):
    """
    When the SDK response omits ``usage_metadata``, cost is unknown (None) and
    token attributes are also ``None`` (we cannot invent a price-bearing count).
    """
    fake_response = MagicMock(spec=["text"])
    fake_response.text = "Hello world"

    model = _build_gemini_model_with_fake_client(
        mock_require_dep, settings, fake_response
    )

    output, cost = model.generate("test prompt")

    assert output == "Hello world"
    assert isinstance(cost, EvaluationCost)
    assert cost.value is None
    assert cost.input_tokens is None
    assert cost.output_tokens is None


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_generate_returns_unknown_cost_for_unregistered_model(
    mock_require_dep, settings
):
    """
    Unknown/custom model names resolve to a default ``DeepEvalModelData`` with
    ``input_price=None`` / ``output_price=None``. Cost must be None (not 0) and
    must not raise; token counts should still ride along on the EvaluationCost.
    """
    fake_response = SimpleNamespace(
        text="Hello world",
        usage_metadata=SimpleNamespace(
            prompt_token_count=42,
            candidates_token_count=7,
        ),
    )

    model = _build_gemini_model_with_fake_client(
        mock_require_dep,
        settings,
        fake_response,
        model_name="gemini-unregistered-experimental",
    )
    # Sanity: the registry really did fall back to a no-price default.
    assert model.model_data.input_price is None
    assert model.model_data.output_price is None

    output, cost = model.generate("test prompt")

    assert output == "Hello world"
    assert isinstance(cost, EvaluationCost)
    assert cost.value is None
    assert cost.input_tokens == 42
    assert cost.output_tokens == 7


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_calculate_cost_unit(mock_require_dep, settings):
    """Direct unit test for ``calculate_cost`` — registry hit and miss."""
    mock_require_dep.return_value = _make_fake_genai_module()

    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"

    model = GeminiModel(model="gemini-2.5-flash")
    registry = GEMINI_MODELS_DATA.get("gemini-2.5-flash")
    expected = 10_000 * registry.input_price + 2_500 * registry.output_price

    result = model.calculate_cost(10_000, 2_500)
    assert isinstance(result, EvaluationCost)
    assert result == expected
    assert result.input_tokens == 10_000
    assert result.output_tokens == 2_500

    # Pricing missing -> contract is to return None (matches OpenAI/Anthropic).
    model.model_data.input_price = None
    assert model.calculate_cost(10_000, 2_500) is None


########################################
# Cost overrides: ctor params + env    #
########################################


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_ctor_cost_params_override_registry(mock_require_dep, settings):
    """
    Explicit ``cost_per_input_token`` / ``cost_per_output_token`` passed to
    the constructor must override whatever the built-in registry says.
    """
    mock_require_dep.return_value = _make_fake_genai_module()

    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"

    custom_input = 0.000001
    custom_output = 0.000002
    model = GeminiModel(
        model="gemini-2.5-flash",
        cost_per_input_token=custom_input,
        cost_per_output_token=custom_output,
    )

    assert model.model_data.input_price == custom_input
    assert model.model_data.output_price == custom_output


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_settings_cost_env_vars_used_as_fallback(
    mock_require_dep, settings
):
    """
    When no ctor cost params are provided, GeminiModel should fall back to
    ``GEMINI_COST_PER_INPUT_TOKEN`` / ``GEMINI_COST_PER_OUTPUT_TOKEN`` from
    settings (i.e. env vars).
    """
    mock_require_dep.return_value = _make_fake_genai_module()

    env_input = 0.0000005
    env_output = 0.0000015
    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"
        settings.GEMINI_COST_PER_INPUT_TOKEN = env_input
        settings.GEMINI_COST_PER_OUTPUT_TOKEN = env_output

    model = GeminiModel(model="gemini-2.5-flash")

    assert model.model_data.input_price == env_input
    assert model.model_data.output_price == env_output


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_ctor_cost_params_take_precedence_over_env(
    mock_require_dep, settings
):
    """
    Explicit ctor cost params must win over ``GEMINI_COST_PER_INPUT_TOKEN``
    / ``GEMINI_COST_PER_OUTPUT_TOKEN`` env vars.
    """
    mock_require_dep.return_value = _make_fake_genai_module()

    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"
        settings.GEMINI_COST_PER_INPUT_TOKEN = 0.0000099
        settings.GEMINI_COST_PER_OUTPUT_TOKEN = 0.0000099

    ctor_input = 0.000001
    ctor_output = 0.000002
    model = GeminiModel(
        model="gemini-2.5-flash",
        cost_per_input_token=ctor_input,
        cost_per_output_token=ctor_output,
    )

    assert model.model_data.input_price == ctor_input
    assert model.model_data.output_price == ctor_output


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_custom_cost_used_in_generate(mock_require_dep, settings):
    """
    End-to-end: a custom cost set via ctor must be reflected in the
    ``EvaluationCost`` returned by ``generate``.
    """
    fake_response = SimpleNamespace(
        text="hi",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
        ),
    )

    custom_input = 0.000010
    custom_output = 0.000020

    fake_genai = _make_fake_genai_module()
    fake_genai.types.GenerateContentConfig = lambda **kwargs: kwargs
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_response

    def _fake_require_dependency(name, *args, **kwargs):
        if name == "google.genai":
            return fake_genai
        raise AssertionError(f"Unexpected dependency: {name}")

    mock_require_dep.side_effect = _fake_require_dependency

    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"

    model = GeminiModel(
        model="gemini-2.5-flash",
        cost_per_input_token=custom_input,
        cost_per_output_token=custom_output,
    )
    model.load_model = lambda *a, **kw: fake_client

    output, cost = model.generate("test prompt")

    expected = 100 * custom_input + 50 * custom_output
    assert output == "hi"
    assert isinstance(cost, EvaluationCost)
    assert abs(float(cost) - expected) < 1e-12
    assert cost.input_tokens == 100
    assert cost.output_tokens == 50


class _Schema(BaseModel):
    field: int


_USAGE = SimpleNamespace(prompt_token_count=1, candidates_token_count=1)


def _structured_model(mock_require_dep, settings, response):
    model = _build_gemini_model_with_fake_client(
        mock_require_dep, settings, response
    )
    client = model.load_model()
    client.aio.models.generate_content = AsyncMock(return_value=response)
    return model


def _run_sync(model, schema):
    return model.generate("p", schema=schema)


def _run_async(model, schema):
    return asyncio.run(model.a_generate("p", schema=schema))


@pytest.mark.parametrize("run", [_run_sync, _run_async])
@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_structured_output_returns_parsed_as_is(
    mock_require_dep, settings, run
):
    parsed = _Schema(field=7)
    response = SimpleNamespace(
        parsed=parsed, text='{"field": 1}', usage_metadata=_USAGE
    )
    model = _structured_model(mock_require_dep, settings, response)

    output, _ = run(model, _Schema)

    assert output is parsed


@pytest.mark.parametrize("run", [_run_sync, _run_async])
@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_structured_output_falls_back_to_text_when_parsed_is_none(
    mock_require_dep, settings, run
):
    response = SimpleNamespace(
        parsed=None,
        text='```json\n{"field": 1}\n```',
        usage_metadata=_USAGE,
    )
    model = _structured_model(mock_require_dep, settings, response)

    output, _ = run(model, _Schema)

    assert isinstance(output, _Schema)
    assert output.field == 1


@pytest.mark.parametrize("run", [_run_sync, _run_async])
@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_structured_output_raises_on_invalid_json_text(
    mock_require_dep, settings, run
):
    response = SimpleNamespace(
        parsed=None, text="not json at all", usage_metadata=_USAGE
    )
    model = _structured_model(mock_require_dep, settings, response)

    with pytest.raises(DeepEvalError):
        run(model, _Schema)
