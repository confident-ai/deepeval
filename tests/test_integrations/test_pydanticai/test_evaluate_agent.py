import asyncio
import os
import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from bencheval.integrations.pydantic_ai.instrumentator import (
    BenchEvalInstrumentationSettings,
)
from bencheval.metrics import AnswerRelevancyMetric
from bencheval.dataset import EvaluationDataset, Golden
from bencheval.evaluate.configs import AsyncConfig
from bencheval.tracing import next_agent_span

dataset = EvaluationDataset(goldens=[Golden(input="What's 7 * 8?")])

answer_relavancy_metric = AnswerRelevancyMetric()

agent = Agent(
    "openai:gpt-4o-mini",
    system_prompt="Be concise, reply with one sentence.",
    capabilities=[Instrumentation(settings=BenchEvalInstrumentationSettings())],
)


async def run_agent(input: str):
    with next_agent_span(metrics=[answer_relavancy_metric]):
        return await agent.run(input)


def run_eval():
    # use the ASYNC iterator path so it collects and awaits our tasks,
    # then finalizes and serializes traces.
    # don't try / except pass.. or we won't know what went wrong.
    for golden in dataset.evals_iterator(
        async_config=AsyncConfig(run_async=True),
        metrics=[answer_relavancy_metric],
    ):
        task = asyncio.create_task(run_agent(golden.input))
        dataset.evaluate(task)


@pytest.mark.skipif(
    os.getenv("OPENAI_API_KEY") is None
    or not os.getenv("OPENAI_API_KEY").strip(),
    reason="needs OPENAI_API_KEY",
)
def test_evaluate_agent():
    run_eval()

    print(answer_relavancy_metric)
    print(answer_relavancy_metric.score)
    print(answer_relavancy_metric.reason)
    print(answer_relavancy_metric.success)
    print(answer_relavancy_metric.evaluation_cost)
    print(answer_relavancy_metric.evaluation_model)
    print(answer_relavancy_metric.evaluation_model)

    assert answer_relavancy_metric.score is not None
    assert answer_relavancy_metric.score > 0.0
