import pytest

from deepeval.dataset import ConversationalGolden
from deepeval.simulator import ConversationSimulator
from deepeval.test_case import Turn
from tests.test_core.test_simulator.helpers import StaticSimulatorModel


class AsyncAgent:
    async def __call__(self, input):
        return Turn(role="assistant", content=f"Reply to {input}")


def wrapped_agent(input):
    return AsyncAgent()(input)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("callback", [AsyncAgent(), wrapped_agent])
def test_simulator_awaits_callback_result(async_mode, callback):
    simulator = ConversationSimulator(
        model_callback=callback,
        simulator_model=StaticSimulatorModel(),
        async_mode=async_mode,
    )
    golden = ConversationalGolden.model_validate(
        {"scenario": "Refund", "expected_outcome": "Done."}
    )

    result = simulator.simulate([golden], max_user_simulations=1, stream=False)

    user, assistant = result[0].turns
    assert assistant.role == "assistant"
    assert assistant.content == f"Reply to {user.content}"
