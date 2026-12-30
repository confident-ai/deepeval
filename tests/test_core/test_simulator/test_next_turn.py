import json

import pytest

from deepeval.dataset import ConversationalGolden
from deepeval.simulator import (
    ConversationSimulator,
    SimulationNode,
    SimulationState,
    default_simulation_node,
)
from deepeval.simulator.controller import end, proceed
from deepeval.test_case import Turn
from tests.test_core.test_simulator.helpers import (
    StaticSimulatorModel,
    static_callback,
)


def make_golden(**kwargs) -> ConversationalGolden:
    return ConversationalGolden(**{"scenario": "Refund", **kwargs})


def default_graph() -> SimulationNode:
    return default_simulation_node()


def routed_graph() -> SimulationNode:
    root = SimulationNode(action=lambda: "I need a refund", name="root")
    details = default_simulation_node(name="details")
    goodbye = SimulationNode(action=lambda: "Bye", terminal=True, name="bye")
    root.add_node(details, when="Asks for details")
    details.add_node(root, when="Starts over")
    details.add_node(goodbye, when="Confirms the refund")
    return root


def capped_graph() -> SimulationNode:
    return SimulationNode(action=lambda: "Hello?", max_visits=2)


def drive(golden, build_graph, max_user_simulations, **options):
    """Runs a conversation the way a remote caller does: a new simulator for
    every step, with the state sent as JSON in between."""
    model = options.pop("model")
    turns, state, thread_ids = None, None, set()
    while True:
        step = ConversationSimulator(
            simulator_model=model, simulation_graph=build_graph(), **options
        ).next_turn(
            golden,
            turns=turns,
            state=state,
            max_user_simulations=max_user_simulations,
        )
        thread_ids.add(step.state.thread_id)
        if step.completed:
            assert len(thread_ids) == 1
            return step.turns
        assert step.turns[-1].role == "user"
        turns = [*step.turns, static_callback(step.turns[-1].content)]
        state = SimulationState(**json.loads(step.state.model_dump_json()))


@pytest.mark.parametrize("async_mode", [True, False])
@pytest.mark.parametrize(
    "golden, build_graph, max_user_simulations, model_options, options",
    [
        (make_golden(), default_graph, 3, {}, {}),
        (
            make_golden(expected_outcome="Refunded"),
            default_graph,
            3,
            {"expected_outcome_complete": True},
            {},
        ),
        (
            make_golden(expected_outcome="Refunded"),
            default_graph,
            2,
            {},
            {},
        ),
        (make_golden(), routed_graph, 10, {"edge_indices": [1, 1, 1, 2]}, {}),
        (make_golden(), routed_graph, 4, {"edge_indices": [None, 1]}, {}),
        (make_golden(), capped_graph, 5, {}, {}),
        (
            make_golden(),
            default_graph,
            5,
            {},
            {
                "stopping_controller": lambda simulated_user_turns: (
                    end() if simulated_user_turns == 2 else proceed()
                )
            },
        ),
        (
            make_golden(
                turns=[
                    Turn(role="user", content="Hi"),
                    Turn(role="assistant", content="Hello"),
                ]
            ),
            routed_graph,
            3,
            {"edge_indices": [1]},
            {},
        ),
        (
            make_golden(turns=[Turn(role="user", content="Hi")]),
            default_graph,
            2,
            {},
            {},
        ),
    ],
    ids=[
        "turn-limit",
        "outcome-reached",
        "outcome-not-reached",
        "routes-to-terminal-node",
        "routes-until-turn-limit",
        "max-visits",
        "custom-stopping-controller",
        "history-ends-with-assistant",
        "history-ends-with-user",
    ],
)
def test_next_turn_has_the_same_conversation_as_simulate(
    async_mode,
    golden,
    build_graph,
    max_user_simulations,
    model_options,
    options,
):
    simulated = ConversationSimulator(
        model_callback=static_callback,
        simulator_model=StaticSimulatorModel(**model_options),
        simulation_graph=build_graph(),
        async_mode=async_mode,
        **options,
    ).simulate([golden], max_user_simulations=max_user_simulations)

    driven = drive(
        golden,
        build_graph,
        max_user_simulations,
        model=StaticSimulatorModel(**model_options),
        async_mode=async_mode,
        **options,
    )

    assert [(t.role, t.content) for t in driven] == [
        (t.role, t.content) for t in simulated[0].turns
    ]


@pytest.mark.parametrize("async_mode", [True, False])
def test_stopped_step_does_not_await_reply_to_existing_user_turn(async_mode):
    golden = make_golden(turns=[Turn(role="user", content="Never mind")])
    simulator = ConversationSimulator(
        simulator_model=StaticSimulatorModel(),
        stopping_controller=end,
        async_mode=async_mode,
    )

    step = simulator.next_turn(golden)

    assert step.completed
    assert step.turns == golden.turns
    assert not step.awaiting_reply


def test_retrying_a_step_that_awaits_a_reply_simulates_nothing_new():
    model = StaticSimulatorModel()
    simulator = ConversationSimulator(simulator_model=model)
    first = simulator.next_turn(make_golden(), max_user_simulations=1)
    calls = len(model.schema_calls)

    retried = simulator.next_turn(
        make_golden(),
        turns=first.turns,
        state=first.state,
        max_user_simulations=1,
    )

    assert first.awaiting_reply
    assert retried == first
    assert len(model.schema_calls) == calls


def test_next_turn_leaves_its_arguments_unchanged():
    golden = make_golden(
        turns=[
            Turn(role="user", content="Hi"),
            Turn(role="assistant", content="Hello"),
        ]
    )
    simulator = ConversationSimulator(simulator_model=StaticSimulatorModel())
    first = simulator.next_turn(golden)
    turns = [*first.turns, static_callback("x")]
    state = first.state.model_copy(deep=True)

    simulator.next_turn(golden, turns=turns, state=state)

    assert len(golden.turns) == 2
    assert len(turns) == 4
    assert state == first.state


def test_state_from_another_graph_is_rejected():
    simulator = ConversationSimulator(simulator_model=StaticSimulatorModel())

    with pytest.raises(ValueError, match="doesn't match the simulation graph"):
        simulator.next_turn(
            make_golden(),
            turns=[],
            state=SimulationState(thread_id="t", node=3),
        )


def test_simulate_still_needs_an_agent():
    simulator = ConversationSimulator(simulator_model=StaticSimulatorModel())

    with pytest.raises(TypeError, match="exactly one of `model_callback`"):
        simulator.simulate([make_golden()])


def test_sync_mode_never_calls_the_model_asynchronously():
    class SyncOnlyModel(StaticSimulatorModel):
        async def a_generate(self, prompt, schema=None):
            raise AssertionError("called asynchronously")

    simulator = ConversationSimulator(
        simulator_model=SyncOnlyModel(edge_indices=[1]),
        simulation_graph=_static_loop(),
        async_mode=False,
    )
    golden = make_golden(expected_outcome="Refunded")

    first = simulator.next_turn(golden)
    second = simulator.next_turn(
        golden, turns=[*first.turns, static_callback("x")], state=first.state
    )

    assert second.turns[-1].content == "Still there?"


def _static_loop() -> SimulationNode:
    root = SimulationNode(action=lambda: "Hi", name="root")
    root.add_node(
        SimulationNode(action=lambda: "Still there?", name="next"),
        when="Replies",
    )
    return root
