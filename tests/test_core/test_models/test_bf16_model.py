import warnings
from unittest.mock import MagicMock, Mock, patch

import pytest
from pydantic import BaseModel

from deepeval.constants import ProviderSlug as PS
from deepeval.errors import DeepEvalError
from deepeval.models import BF16Model
from deepeval.models.llms.constants import BF16_MODELS_DATA, DEFAULT_BF16_MODEL
from deepeval.models.retry_policy import BF16_ERROR_POLICY, get_retry_policy_for
from deepeval.models.utils import EvaluationCost
from deepeval.test_case import Audio


class SampleSchema(BaseModel):
    """Sample schema for structured output testing."""

    field1: str
    field2: int


class TestBF16Model:
    """Offline unit test suite for BF16Model."""

    def test_init_defaults(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model()
        assert model.name == DEFAULT_BF16_MODEL
        assert model.base_url == "https://api.bf16.ai/v1"
        assert model.temperature == 0.0
        assert model.generation_kwargs == {}
        assert model.get_model_name() == f"{DEFAULT_BF16_MODEL} (BF16)"

    def test_init_with_explicit_args_and_trailing_slash_base_url(
        self, settings
    ):
        model = BF16Model(
            model="qwen/qwen4-35b-a3b-uncensored",
            api_key="explicit-key",
            base_url="https://proxy.example.com/bf16/v1/",
            temperature=0.3,
            cost_per_input_token=0.0001,
            cost_per_output_token=0.0002,
            generation_kwargs={"max_tokens": 512, "top_p": 0.9},
        )
        assert model.name == "qwen/qwen4-35b-a3b-uncensored"
        assert model.base_url == "https://proxy.example.com/bf16/v1"
        assert model.temperature == 0.3
        assert model.cost_per_input_token == 0.0001
        assert model.cost_per_output_token == 0.0002
        assert model.generation_kwargs == {"max_tokens": 512, "top_p": 0.9}
        assert model.api_key.get_secret_value() == "explicit-key"

    def test_init_reads_settings_fallbacks(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "env-bf16-key"
            settings.BF16_MODEL_NAME = "zai-org/glm-5.3-flash-uncensored"
            settings.BF16_BASE_URL = "https://custom.bf16.example/v1/"
            settings.BF16_COST_PER_INPUT_TOKEN = 1e-6
            settings.BF16_COST_PER_OUTPUT_TOKEN = 2e-6
            settings.TEMPERATURE = 0.2

        model = BF16Model()
        assert model.name == "zai-org/glm-5.3-flash-uncensored"
        assert model.base_url == "https://custom.bf16.example/v1"
        assert model.cost_per_input_token == 1e-6
        assert model.cost_per_output_token == 2e-6
        assert model.temperature == 0.2

    def test_init_missing_api_key_raises(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = None

        with pytest.raises(DeepEvalError, match="BF16_API_KEY"):
            BF16Model()

    def test_init_rejects_negative_temperature_and_costs(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        with pytest.raises(DeepEvalError, match="Temperature"):
            BF16Model(temperature=-0.1)

        with pytest.raises(DeepEvalError, match="BF16_COST_PER_INPUT_TOKEN"):
            BF16Model(cost_per_input_token=-0.01)

        with pytest.raises(DeepEvalError, match="BF16_COST_PER_OUTPUT_TOKEN"):
            BF16Model(cost_per_output_token=-0.01)

    def test_dynamic_model_names_accepted(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        for model_name in (
            "bf16/auto",
            "bf16/auto:fast",
            "bf16/auto:coding",
            "custom/future-model",
        ):
            model = BF16Model(model=model_name)
            assert model.name == model_name

    @patch("deepeval.models.llms.gateway_model.AsyncOpenAI")
    def test_generate_with_generation_kwargs(
        self, mock_async_openai_class, settings
    ):
        mock_client = MagicMock()
        mock_async_openai_class.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content="bf16 response"))]
        mock_completion.usage.prompt_tokens = 1000
        mock_completion.usage.completion_tokens = 500
        mock_completion.usage.cost = None
        mock_completion.cost = None

        call_args = {}

        async def async_create(*args, **kwargs):
            call_args.update(kwargs)
            return mock_completion

        mock_client.chat.completions.create = async_create

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model(
            model="deepseek/deepseek-v4.1-flash-uncensored",
            generation_kwargs={"max_tokens": 512, "top_p": 0.9},
        )
        output, cost = model.generate("test prompt")

        assert call_args["model"] == "deepseek/deepseek-v4.1-flash-uncensored"
        assert call_args["messages"] == [
            {"role": "user", "content": "test prompt"}
        ]
        assert call_args["temperature"] == 0.0
        assert call_args["max_tokens"] == 512
        assert call_args["top_p"] == 0.9
        assert output == "bf16 response"
        expected_cost = (1000 * 0.0765 / 1e6) + (500 * 0.342 / 1e6)
        assert isinstance(cost, EvaluationCost)
        assert cost == pytest.approx(expected_cost)
        assert cost.input_tokens == 1000
        assert cost.output_tokens == 500

    @patch("deepeval.models.llms.gateway_model.AsyncOpenAI")
    async def test_async_generate(self, mock_async_openai_class, settings):
        mock_client = MagicMock()
        mock_async_openai_class.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [Mock(message=Mock(content="async reply"))]
        mock_completion.usage.prompt_tokens = 200
        mock_completion.usage.completion_tokens = 100
        mock_completion.usage.cost = None
        mock_completion.cost = None

        async def async_create(*args, **kwargs):
            return mock_completion

        mock_client.chat.completions.create = async_create

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model()
        output, cost = await model.a_generate("async prompt")

        assert output == "async reply"
        expected_cost = (200 * 0.0765 / 1e6) + (100 * 0.342 / 1e6)
        assert cost == pytest.approx(expected_cost)

    @patch("deepeval.models.llms.gateway_model.AsyncOpenAI")
    def test_generate_with_structured_outputs(
        self, mock_async_openai_class, settings
    ):
        mock_client = MagicMock()
        mock_async_openai_class.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [
            Mock(message=Mock(content='{"field1": "ok", "field2": 7}'))
        ]
        mock_completion.usage.prompt_tokens = 10
        mock_completion.usage.completion_tokens = 20
        mock_completion.usage.cost = None
        mock_completion.cost = None

        call_args = {}

        async def async_create(*args, **kwargs):
            call_args.update(kwargs)
            return mock_completion

        mock_client.chat.completions.create = async_create

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model()
        output, _ = model.generate("test prompt", schema=SampleSchema)

        assert call_args["response_format"]["type"] == "json_schema"
        assert call_args["response_format"]["json_schema"]["strict"] is True
        assert (
            call_args["response_format"]["json_schema"]["name"]
            == "SampleSchema"
        )
        assert isinstance(output, SampleSchema)
        assert output.field1 == "ok"
        assert output.field2 == 7

    @patch("deepeval.models.llms.gateway_model.AsyncOpenAI")
    def test_generate_with_structured_outputs_fallback(
        self, mock_async_openai_class, settings
    ):
        mock_client = MagicMock()
        mock_async_openai_class.return_value = mock_client
        mock_completion = Mock()
        mock_completion.choices = [
            Mock(message=Mock(content='{"field1": "fallback", "field2": 99}'))
        ]
        mock_completion.usage.prompt_tokens = 10
        mock_completion.usage.completion_tokens = 20
        mock_completion.usage.cost = None
        mock_completion.cost = None

        attempts = {"count": 0}

        async def async_create(*args, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise Exception("Structured outputs not supported")
            return mock_completion

        mock_client.chat.completions.create = async_create

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            output, _ = model.generate("test prompt", schema=SampleSchema)

        assert len(caught) == 1
        assert "Structured outputs not supported" in str(caught[0].message)
        assert isinstance(output, SampleSchema)
        assert output.field1 == "fallback"
        assert output.field2 == 99

    @pytest.mark.parametrize(
        "model_id, input_per_1m, output_per_1m",
        [
            ("deepseek/deepseek-v4.1-flash-uncensored", 0.0765, 0.342),
            ("deepseek/deepseek-v4.1-flash-uncensored-fast", 0.108, 0.405),
            ("moonshotai/kimi-k3.1-pro-uncensored", 1.95, 6.90),
            ("qwen/qwen4-35b-a3b-uncensored", 0.058, 0.34),
            ("zai-org/glm-5.3-flash-uncensored", 0.30, 1.12),
            ("zai-org/glm-5.3-uncensored", 1.35, 4.20),
            ("zai-org/glm-5.4-uncensored", 2.00, 4.40),
        ],
    )
    def test_catalog_pricing(
        self, settings, model_id, input_per_1m, output_per_1m
    ):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model(model=model_id)
        cost = model.calculate_cost(
            input_tokens=1_000_000, output_tokens=500_000
        )
        assert isinstance(cost, EvaluationCost)
        assert cost == pytest.approx(input_per_1m + 0.5 * output_per_1m)

    def test_calculate_cost_precedence(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        # 1. Explicit user pricing overrides response cost and catalog pricing
        override_model = BF16Model(
            model="deepseek/deepseek-v4.1-flash-uncensored",
            cost_per_input_token=0.0001,
            cost_per_output_token=0.0002,
        )
        mock_response = Mock()
        mock_response.usage = Mock(cost=0.99)
        assert override_model.calculate_cost(
            input_tokens=100, output_tokens=50, response=mock_response
        ) == pytest.approx(100 * 0.0001 + 50 * 0.0002)

        # 2. API response cost overrides catalog pricing when user pricing unset
        catalog_model = BF16Model(
            model="deepseek/deepseek-v4.1-flash-uncensored"
        )
        assert catalog_model.calculate_cost(
            input_tokens=100, output_tokens=50, response=mock_response
        ) == pytest.approx(0.99)

        # 3. Unknown/router model without overrides or response cost returns None
        dynamic_model = BF16Model(model="bf16/auto")
        assert (
            dynamic_model.calculate_cost(input_tokens=100, output_tokens=50)
            is None
        )

    def test_calculate_cost_requires_paired_overrides(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        input_only = BF16Model(
            model="deepseek/deepseek-v4.1-flash-uncensored",
            cost_per_input_token=0.0001,
        )
        expected_catalog = (1000 * 0.0765 / 1e6) + (500 * 0.342 / 1e6)
        assert input_only.calculate_cost(
            input_tokens=1000, output_tokens=500
        ) == pytest.approx(expected_catalog)

        output_only = BF16Model(
            model="deepseek/deepseek-v4.1-flash-uncensored",
            cost_per_output_token=0.0002,
        )
        mock_response = Mock()
        mock_response.usage = Mock(cost=0.42)
        assert output_only.calculate_cost(
            input_tokens=1000, output_tokens=500, response=mock_response
        ) == pytest.approx(0.42)

    def test_valid_multimodal_models_and_simulator_error_paths(self, settings):
        from deepeval.dataset import ConversationalGolden
        from deepeval.simulator import ConversationSimulator
        from deepeval.test_case import Turn

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        expected_multimodal = [
            model_name
            for model_name, model_data in BF16_MODELS_DATA.items()
            if (
                model_data() if callable(model_data) else model_data
            ).supports_multimodal
        ]
        assert BF16Model.valid_multimodal_models == expected_multimodal
        assert (
            "deepseek/deepseek-v4.1-flash-uncensored"
            in BF16Model.valid_multimodal_models
        )
        assert (
            "zai-org/glm-5.3-uncensored"
            not in BF16Model.valid_multimodal_models
        )

        text_only_model = BF16Model(model="zai-org/glm-5.3-uncensored")
        golden = ConversationalGolden(
            scenario="Describe the attached image",
            multimodal=True,
        )

        expected_error = (
            "Available multi-modal models for the BF16Model provider "
            "includes.*deepseek/deepseek-v4.1-flash-uncensored"
        )

        def sync_callback(prompt: str, turns=None):
            return Turn(role="assistant", content="ok")

        sync_simulator = ConversationSimulator(
            model_callback=sync_callback,
            simulator_model=text_only_model,
            async_mode=False,
        )
        with pytest.raises(ValueError, match=expected_error):
            sync_simulator.simulate(conversational_goldens=[golden])

        async def async_callback(prompt: str, turns=None):
            return Turn(role="assistant", content="ok")

        async_simulator = ConversationSimulator(
            model_callback=async_callback,
            simulator_model=text_only_model,
            async_mode=True,
        )
        with pytest.raises(ValueError, match=expected_error):
            async_simulator.simulate(conversational_goldens=[golden])

    def test_capabilities_and_audio_rejection(self, settings):
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        vision_model = BF16Model(
            model="deepseek/deepseek-v4.1-flash-uncensored"
        )
        assert vision_model.supports_multimodal() is True
        assert vision_model.supports_audio() is False
        assert vision_model.supports_structured_outputs() is True
        assert vision_model.supports_json_mode() is True
        assert vision_model.supports_temperature() is True

        text_only_model = BF16Model(model="zai-org/glm-5.3-uncensored")
        assert text_only_model.supports_multimodal() is False
        assert text_only_model.supports_audio() is False

        dynamic_model = BF16Model(model="bf16/auto")
        assert dynamic_model.supports_multimodal() is True
        assert dynamic_model.supports_audio() is None

        clip = Audio.from_bytes(b"RIFF-wav-bytes", "audio/wav")
        with pytest.raises(
            DeepEvalError, match="BF16Model doesn't accept audio"
        ):
            vision_model.generate("Describe this clip", audio=[clip])

    @patch("deepeval.models.llms.gateway_model.OpenAI")
    def test_client_kwargs_headers_and_retry_config(
        self, mock_openai_class, settings
    ):
        mock_openai_class.return_value = Mock()
        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"
            settings.DEEPEVAL_SDK_RETRY_PROVIDERS = []

        model = BF16Model(
            default_headers={"X-Custom-Header": "eval-suite"},
        )
        _ = model.load_model(async_mode=False)

        call_kwargs = mock_openai_class.call_args[1]
        assert call_kwargs["api_key"] == "test-bf16-key"
        assert call_kwargs["base_url"] == "https://api.bf16.ai/v1"
        assert call_kwargs["max_retries"] == 0
        assert call_kwargs["default_headers"] == {
            "X-Custom-Header": "eval-suite"
        }
        assert get_retry_policy_for(PS.BF16) is BF16_ERROR_POLICY

    @patch("deepeval.models.llms.gateway_model.OpenAI")
    def test_generate_raw_response_and_samples(
        self, mock_openai_class, settings
    ):
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content="sample1")),
            Mock(message=Mock(content="sample2")),
        ]
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 20
        mock_response.usage.cost = None
        mock_response.cost = None
        mock_client.chat.completions.create.return_value = mock_response

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"

        model = BF16Model()
        completion, _ = model.generate_raw_response("prompt", top_logprobs=3)
        assert completion is mock_response
        mock_client.chat.completions.create.assert_called_with(
            model=DEFAULT_BF16_MODEL,
            messages=[{"role": "user", "content": "prompt"}],
            temperature=0.0,
            logprobs=True,
            top_logprobs=3,
        )

        samples, _ = model.generate_samples("prompt", n=2, temperature=0.7)
        assert samples == ["sample1", "sample2"]

    def test_native_model_and_initialize_model_routing(
        self, monkeypatch, settings
    ):
        from deepeval.metrics.utils import initialize_model, is_native_model

        with settings.edit(persist=False):
            settings.BF16_API_KEY = "test-bf16-key"
            settings.USE_BF16_MODEL = True
            for flag in (
                "USE_OPENAI_MODEL",
                "USE_ANTHROPIC_MODEL",
                "USE_GEMINI_MODEL",
                "USE_LITELLM",
                "USE_PORTKEY_MODEL",
                "USE_LOCAL_MODEL",
                "USE_AZURE_OPENAI",
                "USE_MOONSHOT_MODEL",
                "USE_GROK_MODEL",
                "USE_DEEPSEEK_MODEL",
                "USE_OPENROUTER_MODEL",
                "USE_AWS_BEDROCK_MODEL",
            ):
                setattr(settings, flag, None)
            settings.LOCAL_MODEL_API_KEY = None

        monkeypatch.setattr("deepeval.metrics.utils.models.SETTINGS", settings)
        monkeypatch.setattr(
            "deepeval.metrics.utils.models.KEY_FILE_HANDLER.fetch_data",
            lambda *_a, **_k: None,
        )

        direct = BF16Model()
        assert is_native_model(direct) is True
        returned, using_native = initialize_model(direct)
        assert returned is direct
        assert using_native is True

        routed, using_native_routed = initialize_model(
            "qwen/qwen4-35b-a3b-uncensored"
        )
        assert isinstance(routed, BF16Model)
        assert routed.name == "qwen/qwen4-35b-a3b-uncensored"
        assert using_native_routed is True

    def test_catalog_contains_default_model(self):
        assert DEFAULT_BF16_MODEL in BF16_MODELS_DATA

    def test_set_bf16_without_model_rejects_before_switching_provider(
        self, settings
    ):
        from typer.testing import CliRunner

        from deepeval.cli.main import app as cli_app

        with settings.edit(persist=False):
            settings.USE_OPENAI_MODEL = True
            settings.USE_BF16_MODEL = None
            settings.BF16_MODEL_NAME = None

        runner = CliRunner()
        result = runner.invoke(cli_app, ["set-bf16"])

        assert result.exit_code != 0
        assert settings.USE_OPENAI_MODEL is True
        assert settings.USE_BF16_MODEL is None
