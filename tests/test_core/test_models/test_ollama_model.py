import pytest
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


########################################
# Per-call clients are closed
########################################


class _FakeChatClient:
    """Ollama client stub that records whether it was closed."""

    def __init__(self, *args, raises=None, **kwargs):
        self.kwargs = kwargs
        self.raises = raises
        self.closed = False

    def chat(self, **kwargs):
        from types import SimpleNamespace

        if self.raises:
            raise self.raises
        return SimpleNamespace(message=SimpleNamespace(content="ok"))

    def close(self):
        self.closed = True


class _FakeAsyncChatClient(_FakeChatClient):
    async def chat(self, **kwargs):
        return _FakeChatClient.chat(self, **kwargs)

    async def close(self):
        self.closed = True


def _model_with_clients(mock_require_dep, client_kwargs=None, **client_opts):
    """An OllamaModel whose load_model() hands out fresh fake clients and records them."""
    mock_require_dep.return_value = make_fake_ollama_module(_RecordingClient)
    model = OllamaModel(
        model="llama3",
        base_url="http://localhost:11434",
        **(client_kwargs or {}),
    )
    built = []

    def load_model(async_mode=False):
        cls = _FakeAsyncChatClient if async_mode else _FakeChatClient
        client = cls(**client_opts)
        built.append(client)
        return client

    model.load_model = load_model
    return model, built


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_generate_closes_each_per_call_client(mock_require_dep):
    model, built = _model_with_clients(mock_require_dep)

    for _ in range(3):
        output, _ = model.generate("prompt")
        assert output == "ok"

    assert len(built) == 3
    assert all(c.closed for c in built)


@patch("deepeval.models.llms.ollama_model.require_dependency")
async def test_ollama_a_generate_closes_each_per_call_client(mock_require_dep):
    model, built = _model_with_clients(mock_require_dep)

    for _ in range(3):
        output, _ = await model.a_generate("prompt")
        assert output == "ok"

    assert len(built) == 3
    assert all(c.closed for c in built)


@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_generate_closes_client_when_chat_raises(mock_require_dep):
    import pytest

    model, built = _model_with_clients(
        mock_require_dep, raises=ValueError("bad response")
    )

    with pytest.raises(ValueError):
        # call the undecorated function so the retry policy does not re-run it
        OllamaModel.generate.__wrapped__(model, "prompt")

    assert len(built) == 1 and built[0].closed


@pytest.mark.parametrize(
    "client_kwargs",
    [{"transport": object()}, {"mounts": {"http://": object()}}],
    ids=["transport", "mounts"],
)
@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_keeps_client_open_with_user_supplied_transport(
    mock_require_dep, client_kwargs
):
    model, built = _model_with_clients(
        mock_require_dep, client_kwargs=client_kwargs
    )

    model.generate("prompt")

    assert len(built) == 1 and not built[0].closed


@pytest.mark.parametrize(
    "client_kwargs",
    [{"transport": None}, {"mounts": {}}, {"mounts": {"http://": None}}],
    ids=["transport-none", "empty-mounts", "none-mount"],
)
@patch("deepeval.models.llms.ollama_model.require_dependency")
def test_ollama_closes_client_when_httpx_owns_the_transport(
    mock_require_dep, client_kwargs
):
    model, built = _model_with_clients(
        mock_require_dep, client_kwargs=client_kwargs
    )

    model.generate("prompt")

    assert len(built) == 1 and built[0].closed


def _real_ollama_model(monkeypatch, **client_kwargs):
    """An OllamaModel that builds real ollama clients; only chat() is stubbed (no network)."""
    import ollama
    from types import SimpleNamespace

    response = SimpleNamespace(message=SimpleNamespace(content="ok"))

    def chat(self, **kwargs):
        return response

    async def a_chat(self, **kwargs):
        return response

    monkeypatch.setattr(ollama.Client, "chat", chat)
    monkeypatch.setattr(ollama.AsyncClient, "chat", a_chat)

    model = OllamaModel(
        model="llama3", base_url="http://localhost:11434", **client_kwargs
    )
    built = []
    build = model._build_client

    def recording_build(cls):
        client = build(cls)
        built.append(client)
        return client

    model._build_client = recording_build
    return model, built


def test_ollama_generate_closes_real_http_client(monkeypatch):
    import ollama

    model, built = _real_ollama_model(monkeypatch)

    model.generate("prompt")

    assert len(built) == 1 and isinstance(built[0], ollama.Client)
    assert built[0]._client.is_closed


async def test_ollama_a_generate_closes_real_http_client(monkeypatch):
    import ollama

    model, built = _real_ollama_model(monkeypatch)

    await model.a_generate("prompt")

    assert len(built) == 1 and isinstance(built[0], ollama.AsyncClient)
    assert built[0]._client.is_closed


def test_ollama_leaves_user_mounted_transport_open(monkeypatch):
    """A transport the caller mounts is not closed by the per-call cleanup."""
    import httpx

    class TrackingTransport(httpx.HTTPTransport):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    transport = TrackingTransport()
    model, built = _real_ollama_model(
        monkeypatch, mounts={"http://": transport}
    )

    model.generate("prompt")
    model.generate("prompt")

    assert len(built) == 2
    assert not transport.closed
    transport.close()
