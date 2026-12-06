from agents import Agent, add_trace_processor
from bencheval.openai_agents import BenchEvalTracingProcessor, Runner

add_trace_processor(BenchEvalTracingProcessor())

# Replace with your agent code
agent = Agent(name="Assistant", instructions="You are a helpful assistant")
result = Runner.run_sync(
    starting_agent=agent,
    input="Write a haiku about recursion in programming.",
    metric_collection="task_completion",
)
