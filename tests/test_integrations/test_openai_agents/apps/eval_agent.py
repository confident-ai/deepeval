"""
Eval OpenAI Agent
Complexity: MEDIUM - Uses BenchEvalAgent for metric collection
"""

from agents import ModelSettings
from bencheval.openai_agents import Agent as BenchEvalAgent

# Use BenchEvalAgent to test metric_collection passing
agent = BenchEvalAgent(
    name="EvalAgent",
    instructions="You are a helpful assistant.",
    model="gpt-4o",
    model_settings=ModelSettings(temperature=0.0),
    llm_metric_collection="test_llm_metrics",
    agent_metric_collection="test_agent_metrics",
)
