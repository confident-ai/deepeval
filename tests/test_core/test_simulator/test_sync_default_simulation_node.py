import pytest

from deepeval.dataset import ConversationalGolden
from deepeval.models import DeepEvalBaseLLM
from deepeval.simulator import ConversationSimulator
from deepeval.simulator.schema import SimulatedInput
from deepeval.test_case import Turn


class _SyncOnlySimulatorModel(DeepEvalBaseLLM):
    def __init__(self):
        self.sync_calls = 0
        self.async_calls = 0

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        self.sync_calls += 1
        if schema is SimulatedInput:
            return SimulatedInput(
                simulated_input=f"sync user turn {self.sync_calls}"
            )
        return f'{{"simulated_input": "sync user turn {self.sync_calls}"}}'

    async def a_generate(self, prompt: str, schema=None):
        self.async_calls += 1
        raise AssertionError(
            "a_generate must not be called when async_mode=False"
        )

    def get_model_name(self) -> str:
        return "sync-only-simulator-model"


class _AsyncOnlySimulatorModel(DeepEvalBaseLLM):
    def __init__(self):
        self.sync_calls = 0
        self.async_calls = 0

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        self.sync_calls += 1
        raise AssertionError("generate must not be called when async_mode=True")

    async def a_generate(self, prompt: str, schema=None):
        self.async_calls += 1
        if schema is SimulatedInput:
            return SimulatedInput(
                simulated_input=f"async user turn {self.async_calls}"
            )
        return f'{{"simulated_input": "async user turn {self.async_calls}"}}'

    def get_model_name(self) -> str:
        return "async-only-simulator-model"


def _sync_callback(input: str, turns=None, thread_id=None) -> Turn:
    return Turn(role="assistant", content=f"reply to {input}")


async def _async_callback(input: str, turns=None, thread_id=None) -> Turn:
    return Turn(role="assistant", content=f"async reply to {input}")


def test_sync_mode_default_node_uses_sync_generation():
    model = _SyncOnlySimulatorModel()
    simulator = ConversationSimulator(
        model_callback=_sync_callback,
        simulator_model=model,
        async_mode=False,
    )
    golden = ConversationalGolden(scenario="Ask two follow-up questions")

    cases = simulator.simulate([golden], max_user_simulations=2, stream=False)

    assert len(cases) == 1
    assert model.sync_calls == 2
    assert model.async_calls == 0
    user_turns = [t.content for t in cases[0].turns if t.role == "user"]
    assert user_turns == ["sync user turn 1", "sync user turn 2"]


@pytest.mark.asyncio
async def test_sync_mode_default_node_works_inside_running_event_loop():
    model = _SyncOnlySimulatorModel()
    simulator = ConversationSimulator(
        model_callback=_sync_callback,
        simulator_model=model,
        async_mode=False,
    )
    golden = ConversationalGolden(
        scenario="Run sync simulate inside event loop"
    )

    cases = simulator.simulate([golden], max_user_simulations=2, stream=False)

    assert len(cases) == 1
    assert model.sync_calls == 2
    assert model.async_calls == 0


def test_async_mode_default_node_continues_using_async_generation():
    model = _AsyncOnlySimulatorModel()
    simulator = ConversationSimulator(
        model_callback=_async_callback,
        simulator_model=model,
        async_mode=True,
    )
    golden = ConversationalGolden(scenario="Async simulation")

    cases = simulator.simulate([golden], max_user_simulations=2, stream=False)

    assert len(cases) == 1
    assert model.async_calls == 2
    assert model.sync_calls == 0
    user_turns = [t.content for t in cases[0].turns if t.role == "user"]
    assert user_turns == ["async user turn 1", "async user turn 2"]
