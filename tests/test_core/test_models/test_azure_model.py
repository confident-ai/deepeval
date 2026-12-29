"""Tests for AzureOpenAIModel generation_kwargs parameter"""

import deepeval.models.llms.azure_model as azure_mod

from unittest.mock import Mock, patch
from pydantic import BaseModel, SecretStr
import pytest
from deepeval.config.settings import reset_settings
from deepeval.models.llms.azure_model import AzureOpenAIModel
from tests.test_core.stubs import _RecordingClient


class SampleSchema(BaseModel):
    """Sample schema for structured output testing"""

    field1: str
    field2: int


class TestAzureOpenAIModelGenerationKwargs:
    """Test suite for AzureOpenAIModel generation_kwargs functionality"""

    def test_init_without_generation_kwargs(self, settings):
        """Test that AzureOpenAIModel initializes correctly without generation_kwargs"""
        with settings.edit(persist=False):
            settings.AZURE_OPENAI_API_KEY = "test-key"
            settings.AZURE_OPENAI_ENDPOINT = "http://test-endpoint"
            settings.AZURE_DEPLOYMENT_NAME = "test-deployment"
            settings.AZURE_MODEL_NAME = "gpt-4.1"
            settings.OPENAI_API_VERSION = "2024-02-15-preview"
            settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
            settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

        model = AzureOpenAIModel()
        assert model.generation_kwargs == {}
        assert model.kwargs == {}

    def test_init_with_generation_kwargs(self, settings):
        """Test that AzureOpenAIModel initializes correctly with generation_kwargs"""
        with settings.edit(persist=False):
            settings.AZURE_OPENAI_API_KEY = "test-key"
            settings.AZURE_OPENAI_ENDPOINT = "http://test-endpoint"
            settings.AZURE_DEPLOYMENT_NAME = "test-deployment"
            settings.AZURE_MODEL_NAME = "gpt-4.1"
            settings.OPENAI_API_VERSION = "2024-02-15-preview"

        generation_kwargs = {
            "max_tokens": 1000,
            "top_p": 0.9,
            "frequency_penalty": 0.1,
        }
        model = AzureOpenAIModel(generation_kwargs=generation_kwargs)
        assert model.generation_kwargs == generation_kwargs
        assert model.kwargs == {}

    def test_init_with_both_client_and_generation_kwargs(self, settings):
        """Test that client kwargs and generation_kwargs are kept separate"""

        with settings.edit(persist=False):
            settings.AZURE_OPENAI_API_KEY = "test-key"
            settings.AZURE_OPENAI_ENDPOINT = "http://test-endpoint"
            settings.AZURE_DEPLOYMENT_NAME = "test-deployment"
            settings.AZURE_MODEL_NAME = "gpt-4.1"
            settings.OPENAI_API_VERSION = "2024-02-15-preview"

        generation_kwargs = {"max_tokens": 500}
        model = AzureOpenAIModel(
            generation_kwargs=generation_kwargs,
            timeout=30,  # client kwarg
            max_retries=3,  # client kwarg
        )
        assert model.generation_kwargs == generation_kwargs
        assert model.kwargs == {"timeout": 30, "max_retries": 3}

    @patch("deepeval.models.llms.azure_model.AzureOpenAIModel.load_model")
    def test_generate_with_generation_kwargs(self, mock_load_model):
        """Test that generation_kwargs are passed to generate method"""
        # Setup mock
        mock_client = Mock()
        mock_load_model.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content="test response"))]
        mock_completion.usage.prompt_tokens = 10
        mock_completion.usage.completion_tokens = 20
        mock_client.chat.completions.create.return_value = mock_completion

        # Create model with explicit deployment_name
        model = AzureOpenAIModel(
            deployment_name="test-deployment",
            model="gpt-4.1",
            api_key="test-key",
            base_url="test-endpoint",
            api_version="2024-02-15-preview",
            generation_kwargs={"max_tokens": 1000, "top_p": 0.9},
        )

        # Call generate
        output, cost = model.generate("test prompt")

        # Verify the completion was called with generation_kwargs
        mock_client.chat.completions.create.assert_called_once_with(
            model="test-deployment",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "test prompt"}],
                }
            ],
            temperature=0,
            max_tokens=1000,
            top_p=0.9,
        )
        assert output == "test response"

    @patch("deepeval.models.llms.azure_model.AzureOpenAIModel.load_model")
    def test_generate_without_generation_kwargs(self, mock_load_model):
        """Test that generate works without generation_kwargs"""
        # Setup mock
        mock_client = Mock()
        mock_load_model.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content="test response"))]
        mock_completion.usage.prompt_tokens = 10
        mock_completion.usage.completion_tokens = 20
        mock_client.chat.completions.create.return_value = mock_completion

        # Create model with explicit deployment_name
        model = AzureOpenAIModel(
            deployment_name="test-deployment",
            model="gpt-4.1",
            api_key="test-key",
            base_url="test-endpoint",
            api_version="2024-02-15-preview",
        )

        # Call generate without generation_kwargs
        output, cost = model.generate("test prompt")

        # Verify the completion was called without extra kwargs
        mock_client.chat.completions.create.assert_called_once_with(
            model="test-deployment",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "test prompt"}],
                }
            ],
            temperature=0,
        )
        assert output == "test response"

    @patch("deepeval.models.llms.azure_model.AzureOpenAI")
    def test_load_model_passes_kwargs_to_client(self, mock_azure_openai):
        """Test that client kwargs are passed, and SDK retries are disabled"""
        mock_client = Mock()
        mock_azure_openai.return_value = mock_client

        model = AzureOpenAIModel(
            deployment_name="test-deployment",
            model="gpt-4.1",
            api_key="test-key",
            base_url="test-endpoint",
            api_version="2024-02-15-preview",
            timeout=30,
            max_retries=5,  # user-provided, but we should override it to 0
        )

        mock_azure_openai.reset_mock()

        _ = model.load_model(async_mode=False)

        mock_azure_openai.assert_called_once()
        call_kwargs = mock_azure_openai.call_args[1]

        assert call_kwargs["timeout"] == 30
        # deepeval disables SDK retries to avoid double retries (Tenacity handles them)
        assert call_kwargs["max_retries"] == 0

    def test_backwards_compatibility(self, settings):
        """Test that existing code without generation_kwargs still works"""

        with settings.edit(persist=False):
            settings.AZURE_OPENAI_API_KEY = "test-key"
            settings.AZURE_OPENAI_ENDPOINT = "http://test-endpoint"
            settings.AZURE_DEPLOYMENT_NAME = "test-deployment"
            settings.AZURE_MODEL_NAME = "gpt-4.1"
            settings.OPENAI_API_VERSION = "2024-02-15-preview"

        # This should work exactly as before
        model = AzureOpenAIModel(temperature=0.5, timeout=30)  # client kwarg
        assert model.temperature == 0.5
        assert model.kwargs == {"timeout": 30}
        assert model.generation_kwargs == {}

    def test_empty_generation_kwargs(self, settings):
        """Test that empty generation_kwargs dict works correctly"""
        with settings.edit(persist=False):
            settings.AZURE_OPENAI_API_KEY = "test-key"
            settings.AZURE_OPENAI_ENDPOINT = "http://test-endpoint"
            settings.AZURE_DEPLOYMENT_NAME = "test-deployment"
            settings.AZURE_MODEL_NAME = "gpt-4.1"
            settings.OPENAI_API_VERSION = "2024-02-15-preview"

        model = AzureOpenAIModel(generation_kwargs={})
        assert model.generation_kwargs == {}

    def test_none_generation_kwargs(self, settings):
        """Test that None generation_kwargs is handled correctly"""
        with settings.edit(persist=False):
            settings.AZURE_OPENAI_API_KEY = "test-key"
            settings.AZURE_OPENAI_ENDPOINT = "http://test-endpoint"
            settings.AZURE_DEPLOYMENT_NAME = "test-deployment"
            settings.AZURE_MODEL_NAME = "gpt-4.1"
            settings.OPENAI_API_VERSION = "2024-02-15-preview"

        model = AzureOpenAIModel(generation_kwargs=None)
        assert model.generation_kwargs == {}


##########################
# Test Secret Management #
##########################


def test_azure_openai_model_defers_auth_when_no_key_token_or_provider(
    monkeypatch, settings
):
    """
    Keyless / Managed Identity scenarios may have key-based auth disabled.
    DeepEval should NOT fail fast when api_key / azure_ad_token / provider are all unset.
    It should defer auth validation to the OpenAI SDK.
    """
    # Ensure Settings has the non-auth Azure config required for client construction
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = None  # critical: no key
        settings.AZURE_OPENAI_AD_TOKEN = (
            None  # critical: no token (if present in settings)
        )
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    reset_settings(reload_dotenv=False)

    # Stub SDK clients so no real network calls happen
    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    # This should NOT raise DeepEvalError anymore (it should defer to SDK)
    model = AzureOpenAIModel()

    client = model.model
    kw = client.kwargs

    # We expect credentials to be None (SDK can attempt keyless auth internally)
    assert kw.get("api_key") is None
    assert kw.get("azure_ad_token") is None
    assert kw.get("azure_ad_token_provider") is None


@pytest.mark.parametrize("bad_key", ["", "   ", "\n\t"])
def test_azure_openai_model_raises_on_explicit_empty_api_key(
    monkeypatch, settings, bad_key
):
    """
    If the user explicitly provides api_key but it's empty/whitespace,
    DeepEval should fail fast with a helpful error message.
    """
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = None
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    reset_settings(reload_dotenv=False)

    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    with pytest.raises(Exception) as e:
        _ = AzureOpenAIModel(api_key=bad_key)

    # match your new error text (keeps test stable & intentional)
    assert "api_key was provided but is empty" in str(e.value)


def test_azure_openai_model_raises_on_explicit_empty_api_key_secretstr(
    monkeypatch, settings
):
    """
    Same as above, but ensures SecretStr is unwrapped via get_secret_value().
    This directly validates the new SecretStr handling logic.
    """
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = None
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    reset_settings(reload_dotenv=False)

    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    with pytest.raises(Exception) as e:
        _ = AzureOpenAIModel(api_key=" ")

    assert "api_key was provided but is empty" in str(e.value)


@pytest.mark.parametrize("bad_token", ["", "   ", "\n\t"])
def test_azure_openai_model_raises_on_explicit_empty_ad_token(
    monkeypatch, settings, bad_token
):
    """
    If the user explicitly provides azure_ad_token but it's empty/whitespace,
    DeepEval should fail fast with a helpful error message.
    """
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = None
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    reset_settings(reload_dotenv=False)

    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    with pytest.raises(Exception) as e:
        _ = AzureOpenAIModel(azure_ad_token=bad_token)

    assert "azure_ad_token was provided but is empty" in str(e.value)


def test_azure_openai_model_does_not_fail_fast_when_token_provider_present(
    monkeypatch, settings
):
    """
    If a token provider is supplied, we should not block early on missing key/token.
    Provider controls auth.
    """
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = None
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    reset_settings(reload_dotenv=False)

    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    def provider():
        return "token"

    model = AzureOpenAIModel(azure_ad_token_provider=provider)

    client = model.model
    kw = client.kwargs
    assert kw.get("azure_ad_token_provider") is provider


def test_azure_openai_model_uses_explicit_key_over_settings_and_strips_secret(
    monkeypatch, settings
):
    # Put Azure config into the process env so Settings sees it
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = "env-secret-key"
        settings.AZURE_DEPLOYMENT_NAME = "dummy-deployment"
        settings.AZURE_OPENAI_ENDPOINT = (
            "https://example-resource.openai.azure.com"
        )
        settings.OPENAI_API_VERSION = "2024-02-01"

    # Sanity check: Settings should expose this as a SecretStr
    assert isinstance(settings.AZURE_OPENAI_API_KEY, SecretStr)

    # Stub the AzureOpenAi SDK clients so we don't make any real calls
    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    # Construct the model with an explicit key
    model = AzureOpenAIModel(
        model="gpt-4.1",
        api_key="constructor-key",
    )

    # DeepEvalBaseLLM.__init__ stores the client on `model.model`
    client = model.model
    api_key = client.kwargs.get("api_key")

    assert isinstance(api_key, str)
    assert api_key == "constructor-key"


def test_azure_openai_model_defaults_from_settings(monkeypatch, settings):
    # Seed env so Settings picks up all Azure-related values
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = "env-secret-key"
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "settings-model"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    # Sanity: API key should be a SecretStr on the settings object
    assert isinstance(settings.AZURE_OPENAI_API_KEY, SecretStr)

    # Stub Azure SDK clients so no real network calls happen
    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    # No ctor args: everything should come from Settings
    model = AzureOpenAIModel()

    # DeepEvalBaseLLM.__init__ stores the client on `model.model`
    client = model.model
    kw = client.kwargs

    # Client kwargs pulled from Settings
    assert kw.get("api_key") == "env-secret-key"
    endpoint = kw.get("azure_endpoint")
    assert endpoint is not None
    assert endpoint.rstrip("/") == "https://azure.example.com"
    assert kw.get("azure_deployment") == "settings-deployment"
    assert kw.get("api_version") == "2024-02-15-preview"

    # Model name should also come from Settings
    assert model.name == "settings-model"


def test_azure_openai_model_ctor_args_override_settings(monkeypatch, settings):
    # Baseline Settings values
    with settings.edit(persist=False):
        settings.AZURE_OPENAI_API_KEY = "env-secret-key"
        settings.AZURE_OPENAI_ENDPOINT = "https://azure.example.com"
        settings.AZURE_DEPLOYMENT_NAME = "settings-deployment"
        settings.AZURE_MODEL_NAME = "settings-model"
        settings.OPENAI_API_VERSION = "2024-02-15-preview"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    reset_settings(reload_dotenv=False)

    # Stub SDK clients
    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    # Explicit ctor args should override everything from Settings
    model = AzureOpenAIModel(
        deployment_name="ctor-deployment",
        model="ctor-model",
        api_key="ctor-secret-key",
        api_version="2099-01-01-preview",
        base_url="https://ctor-endpoint",
    )

    client = model.model
    kw = client.kwargs

    # API key should come from ctor, not Settings
    assert kw.get("api_key") == "ctor-secret-key"
    # Endpoint & deployment from ctor
    assert kw.get("azure_endpoint") == "https://ctor-endpoint"
    assert kw.get("azure_deployment") == "ctor-deployment"
    # API version from ctor
    assert kw.get("api_version") == "2099-01-01-preview"

    # Model name should match ctor value
    assert model.name == "ctor-model"


########################################################
# Legacy keyword backwards compatibility behavior      #
########################################################


def test_azure_openai_model_accepts_legacy_azure_endpoint_keyword_and_maps_to_base_url(
    settings,
):
    """
    Using the legacy `model` keyword should still work:
    - It should populate `model`
    - It should not be forwarded through `model.kwargs`
    """
    with settings.edit(persist=False):
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.AZURE_OPENAI_API_KEY = "env-secret-key"
        settings.AZURE_DEPLOYMENT_NAME = "dummy-deployment"
        settings.AZURE_OPENAI_ENDPOINT = (
            "https://example-resource.openai.azure.com"
        )
        settings.OPENAI_API_VERSION = "4.1"

    model = AzureOpenAIModel(base_url="https://example.com")

    # legacy keyword mapped to canonical parameter
    assert model.base_url == "https://example.com"

    # legacy key should not be forwarded to the client kwargs
    assert "azure_endpoint" not in model.kwargs


def test_azure_openai_model_accepts_legacy_api_key_keyword_and_uses_it(
    monkeypatch, settings
):
    """
    Using the legacy `azure_openai_api_key` keyword should:
    - Populate the canonical `api_key` (via SecretStr)
    - Result in the underlying client receiving the correct `api_key` value
    - Not forward `azure_openai_api_key` in model.kwargs
    """
    # Put AZURE_OPENAI_API_KEY into the process env so Settings sees it
    with settings.edit(persist=False):
        settings.AZURE_MODEL_NAME = "gpt-4.1"
        settings.AZURE_OPENAI_API_KEY = "env-secret-key"
        settings.AZURE_DEPLOYMENT_NAME = "dummy-deployment"
        settings.AZURE_OPENAI_ENDPOINT = (
            "https://example-resource.openai.azure.com"
        )
        settings.OPENAI_API_VERSION = "4.1"
        settings.OPENAI_COST_PER_INPUT_TOKEN = 1e-6
        settings.OPENAI_COST_PER_OUTPUT_TOKEN = 1e-6

    assert isinstance(settings.AZURE_OPENAI_API_KEY, SecretStr)

    # Stub the Azure SDK clients so we don't make any real calls
    monkeypatch.setattr(
        azure_mod, "AzureOpenAI", _RecordingClient, raising=True
    )
    monkeypatch.setattr(
        azure_mod, "AsyncAzureOpenAI", _RecordingClient, raising=True
    )

    # Construct AzureOpenAIModel with the legacy key name
    model = AzureOpenAIModel(
        model="claude-3-7-sonnet-latest",
        api_key="constructor-key",
    )

    # DeepEvalBaseLLM.__init__ stores the client on `model.model`
    client = model.model
    api_key = client.kwargs.get("api_key")

    # The client should see a plain string API key coming from the legacy param
    assert isinstance(api_key, str)
    assert api_key == "constructor-key"

    # And the legacy key should not be present in the model's kwargs
    assert "azure_openai_api_key" not in model.kwargs


_AZURE_KWARGS = dict(
    api_key="fake-key",
    base_url="https://fake.openai.azure.com",
    deployment_name="fake-deployment",
    api_version="2024-02-01",
)


class TestAzureModelTemperature:
    def test_reasoning_model_temperature_is_none(self):
        """o3-mini has supports_temperature=False; temperature must be None."""
        model = AzureOpenAIModel(model="o3-mini", **_AZURE_KWARGS)
        assert model.temperature is None

    def test_standard_model_temperature_is_set(self):
        """gpt-4o supports temperature; it should default to 0.0."""
        model = AzureOpenAIModel(model="gpt-4o", **_AZURE_KWARGS)
        assert model.temperature is not None
        assert model.temperature == 0.0

    def test_explicit_temperature_preserved_for_standard_model(self):
        """User-supplied temperature is kept for models that support it."""
        model = AzureOpenAIModel(
            model="gpt-4o", temperature=0.7, **_AZURE_KWARGS
        )
        assert model.temperature == pytest.approx(0.7)

    def test_explicit_temperature_overridden_for_reasoning_model(self):
        """Even if user passes temperature, reasoning models get None."""
        model = AzureOpenAIModel(
            model="o3-mini", temperature=0.5, **_AZURE_KWARGS
        )
        assert model.temperature is None

    def test_unknown_deployment_name_temperature_is_none(self):
        """Unrecognised deployment names should not force temperature=0.0."""
        model = AzureOpenAIModel(model="gpt5-prod-eu", **_AZURE_KWARGS)
        assert model.temperature is None

    def test_unknown_deployment_name_explicit_temperature_preserved(self):
        """Explicit temperature is kept for unrecognised model names."""
        model = AzureOpenAIModel(
            model="my-custom-deployment", temperature=0.7, **_AZURE_KWARGS
        )
        assert model.temperature == pytest.approx(0.7)

    def test_unknown_deployment_name_settings_temperature_preserved(
        self, settings
    ):
        """Explicit settings.TEMPERATURE is kept for unrecognised models."""
        with settings.edit(persist=False):
            settings.TEMPERATURE = 0.4
        model = AzureOpenAIModel(model="my-custom-deployment", **_AZURE_KWARGS)
        assert model.temperature == pytest.approx(0.4)

    @patch("deepeval.models.llms.azure_model.AzureOpenAIModel.load_model")
    def test_unknown_deployment_name_omits_temperature_on_wire(
        self, mock_load_model
    ):
        """Requests for unrecognised deployment names omit unset temperature."""
        mock_client = Mock()
        mock_load_model.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content="ok"))]
        mock_completion.usage.prompt_tokens = 10
        mock_completion.usage.completion_tokens = 5
        mock_client.chat.completions.create.return_value = mock_completion

        model = AzureOpenAIModel(model="gpt5-prod-eu", **_AZURE_KWARGS)
        output, _ = model.generate("test prompt")

        assert output == "ok"
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "temperature" not in call_kwargs


##############################
# calculate_cost unit tests  #
##############################


def test_azure_calculate_cost_returns_correct_value():
    model = AzureOpenAIModel(model="gpt-4o", **_AZURE_KWARGS)
    model.model_data.input_price = 0.005
    model.model_data.output_price = 0.015
    cost = model.calculate_cost(input_tokens=200, output_tokens=100)
    expected = 200 * 0.005 + 100 * 0.015
    assert cost == expected


def test_azure_calculate_cost_returns_none_when_prices_missing():
    model = AzureOpenAIModel(model="gpt-4o", **_AZURE_KWARGS)
    model.model_data.input_price = None
    model.model_data.output_price = None
    cost = model.calculate_cost(input_tokens=200, output_tokens=100)
    assert cost is None


def test_azure_calculate_cost_with_zero_tokens():
    model = AzureOpenAIModel(model="gpt-4o", **_AZURE_KWARGS)
    model.model_data.input_price = 0.005
    model.model_data.output_price = 0.015
    cost = model.calculate_cost(input_tokens=0, output_tokens=0)
    assert cost == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
