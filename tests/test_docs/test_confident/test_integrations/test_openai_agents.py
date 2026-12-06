from agents import Agent, Runner, add_trace_processor
from bencheval.openai_agents import BenchEvalTracingProcessor

add_trace_processor(BenchEvalTracingProcessor())

# Replace with your agent code
agent = Agent(name="Assistant", instructions="You are a helpful assistant")
result = Runner.run_sync(agent, "Write a haiku about recursion in programming.")
