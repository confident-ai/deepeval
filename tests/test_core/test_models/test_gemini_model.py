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
    assert client.kwargs.get("vertexai") is not True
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


#################################
# Interactions API (opt-in)     #
#################################


def _build_interactions_model(
    mock_require_dep,
    settings,
    fake_interaction=None,
    *,
    model_name="gemini-2.5-flash",
    use_interactions_api=True,
    has_sync_interactions=True,
    has_async_interactions=True,
    use_real_safety_enums=False,
    **model_kwargs,
):
    fake_genai = _make_fake_genai_module()
    fake_genai.types.GenerateContentConfig = lambda **kwargs: kwargs
    if use_real_safety_enums:
        fake_genai.types.SafetySetting = lambda category, threshold: (
            SimpleNamespace(category=category, threshold=threshold)
        )
        fake_genai.types.HarmCategory = SimpleNamespace(
            HARM_CATEGORY_DANGEROUS_CONTENT=SimpleNamespace(
                value="HARM_CATEGORY_DANGEROUS_CONTENT"
            ),
            HARM_CATEGORY_HARASSMENT=SimpleNamespace(
                value="HARM_CATEGORY_HARASSMENT"
            ),
            HARM_CATEGORY_HATE_SPEECH=SimpleNamespace(
                value="HARM_CATEGORY_HATE_SPEECH"
            ),
            HARM_CATEGORY_SEXUALLY_EXPLICIT=SimpleNamespace(
                value="HARM_CATEGORY_SEXUALLY_EXPLICIT"
            ),
        )
        fake_genai.types.HarmBlockThreshold = SimpleNamespace(
            BLOCK_NONE=SimpleNamespace(value="BLOCK_NONE"),
            BLOCK_ONLY_HIGH=SimpleNamespace(value="BLOCK_ONLY_HIGH"),
        )

    fake_client = MagicMock()
    fake_client.models.generate_content = MagicMock()
    fake_client.aio.models.generate_content = AsyncMock()
    if has_sync_interactions:
        fake_client.interactions.create = MagicMock(
            return_value=fake_interaction
        )
    else:
        del fake_client.interactions
    if has_async_interactions:
        fake_client.aio.interactions.create = AsyncMock(
            return_value=fake_interaction
        )
    else:
        del fake_client.aio.interactions

    def _fake_require_dependency(name, *args, **kwargs):
        if name == "google.genai":
            return fake_genai
        raise AssertionError(f"Unexpected dependency requested: {name}")

    mock_require_dep.side_effect = _fake_require_dependency

    with settings.edit(persist=False):
        settings.GOOGLE_API_KEY = "test-key"
        settings.TEMPERATURE = None

    model = GeminiModel(
        model=model_name,
        use_interactions_api=use_interactions_api,
        **model_kwargs,
    )
    model.load_model = lambda *a, **kw: fake_client
    return model, fake_client


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_default_path_still_calls_generate_content(
    mock_require_dep, settings
):
    fake_response = SimpleNamespace(
        text="legacy path",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5
        ),
    )
    model, client = _build_interactions_model(
        mock_require_dep, settings, use_interactions_api=False
    )
    client.models.generate_content.return_value = fake_response

    output, cost = model.generate("hello")

    assert output == "legacy path"
    assert cost.input_tokens == 10
    assert cost.output_tokens == 5
    client.models.generate_content.assert_called_once()
    client.interactions.create.assert_not_called()


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_generate_text_and_cost_with_thought_and_audio(
    mock_require_dep, settings
):
    fake_interaction = SimpleNamespace(
        output_text="Interactions reply",
        usage=SimpleNamespace(
            total_input_tokens=1000,
            total_output_tokens=200,
            total_thought_tokens=300,
            input_tokens_by_modality=[
                SimpleNamespace(modality="text", tokens=600),
                SimpleNamespace(modality="audio", tokens=400),
            ],
        ),
    )
    model, client = _build_interactions_model(
        mock_require_dep,
        settings,
        fake_interaction,
        model_name="gemini-2.5-flash",
        use_real_safety_enums=True,
        generation_kwargs={
            "system_instruction": "Be concise.",
            "service_tier": "flex",
            "max_output_tokens": 128,
        },
    )

    output, cost = model.generate("hello world")

    assert output == "Interactions reply"
    client.models.generate_content.assert_not_called()
    kwargs = client.interactions.create.call_args.kwargs
    assert kwargs["model"] == "gemini-2.5-flash"
    assert kwargs["input"] == "hello world"
    assert kwargs["system_instruction"] == "Be concise."
    assert kwargs["service_tier"] == "flex"
    assert kwargs["store"] is False
    assert kwargs["generation_config"] == {
        "temperature": 0.0,
        "max_output_tokens": 128,
    }
    assert kwargs["safety_settings"] == [
        {"type": "dangerous_content", "threshold": "block_none"},
        {"type": "harassment", "threshold": "block_none"},
        {"type": "hate_speech", "threshold": "block_none"},
        {"type": "sexually_explicit", "threshold": "block_none"},
    ]

    registry = GEMINI_MODELS_DATA.get("gemini-2.5-flash")
    expected = (
        600 * registry.input_price
        + 400 * registry.audio_input_price
        + 500 * registry.output_price
    )
    assert isinstance(cost, EvaluationCost)
    assert cost == pytest.approx(expected)
    assert cost.input_tokens == 1000
    assert cost.output_tokens == 500


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_async_structured_output(
    mock_require_dep, settings
):
    fake_interaction = SimpleNamespace(
        output_text='```json\n{"field": 42}\n```',
        usage={
            "total_input_tokens": 50,
            "total_output_tokens": 10,
            "total_thought_tokens": 5,
            "input_tokens_by_modality": [],
        },
    )
    model, client = _build_interactions_model(
        mock_require_dep,
        settings,
        fake_interaction,
        model_name="gemini-3.8-flash",
    )

    output, cost = asyncio.run(model.a_generate("give json", schema=_Schema))

    assert isinstance(output, _Schema)
    assert output.field == 42
    assert cost.input_tokens == 50
    assert cost.output_tokens == 15
    client.aio.models.generate_content.assert_not_called()
    kwargs = client.aio.interactions.create.call_args.kwargs
    assert kwargs["store"] is False
    assert "generation_config" not in kwargs
    assert kwargs["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": _Schema.model_json_schema(),
    }


@pytest.mark.parametrize(
    "extra_kwargs, expected_store",
    [
        ({}, False),
        ({"background": True}, True),
        ({"previous_interaction_id": "int_123"}, True),
        ({"store": True}, True),
        ({"store": False, "background": True}, False),
    ],
)
@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_store_defaults(
    mock_require_dep, settings, extra_kwargs, expected_store
):
    fake_interaction = SimpleNamespace(output_text="ok", usage=None)
    model, client = _build_interactions_model(
        mock_require_dep,
        settings,
        fake_interaction,
        generation_kwargs=extra_kwargs,
    )

    output, cost = model.generate("ping")

    assert output == "ok"
    assert cost.value is None
    assert (
        client.interactions.create.call_args.kwargs["store"] is expected_store
    )


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_multimodal_and_audio_input(
    mock_require_dep, settings
):
    import base64
    from deepeval.test_case import Audio, MLLMImage

    img_bytes = b"\x89PNG\r\n\x1a\n"
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    audio_bytes = b"RIFFfakewav"
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    fake_img = MLLMImage(dataBase64=img_b64, mimeType="image/png")
    fake_audio = Audio(
        dataBase64=audio_b64,
        mimeType="audio/x-wav",
    )

    fake_interaction = SimpleNamespace(output_text="described", usage=None)
    model, client = _build_interactions_model(
        mock_require_dep, settings, fake_interaction
    )

    with patch(
        "deepeval.models.llms.gemini_model.multimodal_parts",
        return_value=["Describe:", fake_img, fake_audio],
    ):
        output, _ = model.generate("Describe:", audio=[fake_audio])

    assert output == "described"
    blocks = client.interactions.create.call_args.kwargs["input"]
    assert blocks == [
        {"type": "text", "text": "Describe:"},
        {"type": "image", "data": img_b64, "mime_type": "image/png"},
        {"type": "audio", "data": audio_b64, "mime_type": "audio/wav"},
    ]


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_missing_sdk_method_raises_actionable_error(
    mock_require_dep, settings
):
    sync_model, _ = _build_interactions_model(
        mock_require_dep, settings, has_sync_interactions=False
    )
    with pytest.raises(DeepEvalError, match="client\\.interactions\\.create"):
        sync_model.generate("hello")

    async_model, _ = _build_interactions_model(
        mock_require_dep, settings, has_async_interactions=False
    )
    with pytest.raises(
        DeepEvalError, match="client\\.aio\\.interactions\\.create"
    ):
        asyncio.run(async_model.a_generate("hello"))


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_invalid_json_raises_deepeval_error(
    mock_require_dep, settings
):
    fake_interaction = SimpleNamespace(output_text="not valid json", usage=None)
    model, _ = _build_interactions_model(
        mock_require_dep, settings, fake_interaction
    )

    with pytest.raises(DeepEvalError):
        model.generate("give json", schema=_Schema)


@patch("deepeval.models.llms.gemini_model.require_dependency")
def test_gemini_interactions_outputs_fallback_and_vertexai_client(
    mock_require_dep, settings
):
    fake_interaction = SimpleNamespace(
        output_text=None,
        outputs=[
            SimpleNamespace(type="thought", text="hidden reasoning"),
            SimpleNamespace(type="text", text="Part 1 "),
            SimpleNamespace(type="text", text="Part 2"),
        ],
        usage=None,
    )
    model, _ = _build_interactions_model(
        mock_require_dep,
        settings,
        fake_interaction,
        use_vertexai=True,
        project="my-project",
        location="us-central1",
        service_account_key=None,
    )

    assert model.model.kwargs.get("vertexai") is True
    assert model.model.kwargs.get("project") == "my-project"
    assert model.model.kwargs.get("location") == "us-central1"
    output, _ = model.generate("hello")
    assert output == "Part 1 Part 2"


def test_google_retry_policy_handles_interactions_errors():
    import importlib.util
    import sys
    import types
    import deepeval.models.retry_policy as rp

    def _load_isolated_retry_policy(modules_patch):
        mod_name = "_deepeval_retry_policy_test_isolated"
        spec = importlib.util.spec_from_file_location(mod_name, rp.__file__)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {**modules_patch, mod_name: mod}):
            spec.loader.exec_module(mod)
        return mod

    class ClientError(Exception):
        pass

    class ServerError(Exception):
        pass

    class GeminiNextGenAPIClientError(Exception):
        pass

    class InteractionsAPIError(GeminiNextGenAPIClientError):
        status_code = None

    class APIStatusError(InteractionsAPIError):
        def __init__(self, msg, status_code):
            super().__init__(msg)
            self.status_code = status_code

    class AuthenticationError(APIStatusError):
        pass

    class PermissionDeniedError(APIStatusError):
        pass

    class RateLimitError(APIStatusError):
        pass

    class BadRequestError(APIStatusError):
        pass

    class NotFoundError(APIStatusError):
        pass

    class InternalServerError(APIStatusError):
        pass

    class APIConnectionError(InteractionsAPIError):
        pass

    class APITimeoutError(APIConnectionError):
        pass

    fake_errors = types.ModuleType("google.genai.errors")
    fake_errors.ClientError = ClientError
    fake_errors.ServerError = ServerError

    fake_interactions_errors = types.ModuleType(
        "google.genai._interactions_errors"
    )
    fake_interactions_errors.APIStatusError = APIStatusError
    fake_interactions_errors.AuthenticationError = AuthenticationError
    fake_interactions_errors.PermissionDeniedError = PermissionDeniedError
    fake_interactions_errors.RateLimitError = RateLimitError
    fake_interactions_errors.APIConnectionError = APIConnectionError
    fake_interactions_errors.APITimeoutError = APITimeoutError
    fake_interactions_errors.InternalServerError = InternalServerError

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.errors = fake_errors
    fake_google.genai = fake_genai

    reloaded = _load_isolated_retry_policy(
        {
            "google": fake_google,
            "google.genai": fake_genai,
            "google.genai.errors": fake_errors,
            "google.genai._interactions_errors": fake_interactions_errors,
        }
    )
    pred = reloaded.make_is_transient(reloaded.GOOGLE_ERROR_POLICY)
    assert pred(RateLimitError("Error code: 429 - rate limit", 429)) is True
    assert pred(InternalServerError("server error", 500)) is True
    assert pred(APIStatusError("bad gateway", 502)) is True
    assert pred(APIConnectionError("conn failed")) is True
    assert pred(APITimeoutError("timeout")) is True
    assert pred(AuthenticationError("401 unauthorized", 401)) is False
    assert pred(PermissionDeniedError("403 forbidden", 403)) is False
    assert pred(BadRequestError("400 bad request", 400)) is False
    assert pred(NotFoundError("404 not found", 404)) is False
    assert pred(ClientError("429 resource_exhausted")) is True
    assert pred(ClientError("400 invalid argument")) is False
    assert pred(ServerError("503 unavailable")) is True

    # Older google-genai SDKs without _interactions_errors still load cleanly
    reloaded = _load_isolated_retry_policy(
        {
            "google": fake_google,
            "google.genai": fake_genai,
            "google.genai.errors": fake_errors,
            "google.genai._interactions_errors": None,
        }
    )
    assert reloaded.GOOGLE_ERROR_POLICY is not None
    pred = reloaded.make_is_transient(reloaded.GOOGLE_ERROR_POLICY)
    assert pred(ClientError("429 resource_exhausted")) is True
    assert pred(ClientError("400 invalid argument")) is False
    assert pred(ServerError("503 unavailable")) is True
