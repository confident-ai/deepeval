from unittest.mock import AsyncMock, MagicMock, patch

# Patch initialize_model everywhere the synthesizer imports it
INIT_MODEL_PATHS = [
    "bencheval.synthesizer.synthesizer.initialize_model",
    "bencheval.synthesizer.config.initialize_model",
]


def make_synthesizer(**overrides):
    """Build a Synthesizer with a fake model, no real LLM calls."""
    from bencheval.synthesizer.synthesizer import Synthesizer

    fake_model = MagicMock()
    fake_model.get_model_name.return_value = "fake-model"
    fake_model.generate.return_value = ("fake", 0.0)
    fake_model.a_generate = AsyncMock(return_value=("fake", 0.0))

    defaults = dict(
        model=fake_model,
        async_mode=False,
    )
    defaults.update(overrides)

    with patch(INIT_MODEL_PATHS[0], return_value=(fake_model, True)), patch(
        INIT_MODEL_PATHS[1], return_value=(fake_model, True)
    ):
        synth = Synthesizer(**defaults)
    return synth
