import os
import pytest
from deepeval.metrics import MCPUseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, MLLMImage, ToolCall, ToolCallType
from deepeval.test_case import MCPServer
from deepeval import evaluate
from tests.test_metrics.system_one_fakes import (
    FakeSystemOneModel,
    answer_everything,
)

requires_openai = pytest.mark.skipif(
    os.getenv("OPENAI_API_KEY") is None
    or not os.getenv("OPENAI_API_KEY").strip(),
    reason="OPENAI_API_KEY is not set",
)

current_dir = os.path.dirname(os.path.abspath(__file__))
CAR = os.path.join(current_dir, "images/car.png")


@requires_openai
class TestMCPUseMetric:
    """Tests for answer relevancy metric"""

    def test_normal_sync_metric_measure(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="We offer a 30-day full refund at no extra cost.",
            retrieval_context=[
                "All customers are eligible for a 30 day full refund at no extra cost."
            ],
            context=[
                "All customers are eligible for a 30 day full refund at no extra cost."
            ],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )
        metric = MCPUseMetric(async_mode=False)
        metric.measure(test_case)

        assert metric.score is not None
        assert metric.reason is not None
        assert test_case.multimodal is False

    def test_normal_async_metric_measure(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="We offer a 30-day full refund at no extra cost.",
            retrieval_context=[
                "All customers are eligible for a 30 day full refund at no extra cost."
            ],
            context=[
                "All customers are eligible for a 30 day full refund at no extra cost."
            ],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )
        metric = MCPUseMetric()
        metric.measure(test_case)

        assert metric.score is not None
        assert metric.reason is not None
        assert test_case.multimodal is False

    def test_multimodal_async_metric_measure(self):
        image = MLLMImage(url=CAR)
        test_case = LLMTestCase(
            input=f"What's shown in this image? {image}'",
            expected_output=f"That's an image of a car",
            actual_output=f"That is a car.",
            retrieval_context=[f"Cars are great to look at {image}"],
            context=[f"Cars are great to look at {image}"],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )
        metric = MCPUseMetric()
        metric.measure(test_case)

        assert metric.score is not None
        assert metric.reason is not None
        assert test_case.multimodal is True

    def test_multimodal_sync_metric_measure(self):
        image = MLLMImage(url=CAR)
        test_case = LLMTestCase(
            input=f"What's shown in this image? {image}'",
            expected_output=f"That's an image of a car",
            actual_output=f"That is a car.",
            retrieval_context=[f"Cars are great to look at {image}"],
            context=[f"Cars are great to look at {image}"],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )
        metric = MCPUseMetric(async_mode=False)
        metric.measure(test_case)

        assert metric.score is not None
        assert metric.reason is not None
        assert test_case.multimodal is True

    def test_invalid_model_throws_error_for_multimodal(self):
        image = MLLMImage(url=CAR)
        test_case = LLMTestCase(
            input=f"What's shown in this image? {image}'",
            expected_output=f"That's an image of a car",
            actual_output=f"That is a car.",
            retrieval_context=[f"Cars are great to look at {image}"],
            context=[f"Cars are great to look at {image}"],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )
        with pytest.raises(ValueError):
            metric = MCPUseMetric(async_mode=False, model="gpt-3.5-turbo")
            metric.measure(test_case)

    def test_normal_evaluate_method(self):
        test_case = LLMTestCase(
            input="What if these shoes don't fit?",
            expected_output="We offer a 30-day full refund at no extra cost.",
            actual_output="We offer a 30-day full refund at no extra cost.",
            retrieval_context=[
                "All customers are eligible for a 30 day full refund at no extra cost."
            ],
            context=[
                "All customers are eligible for a 30 day full refund at no extra cost."
            ],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )

        metric = MCPUseMetric()

        results = evaluate([test_case], [metric])

        assert results is not None

    def test_multimodal_evaluate_method(self):
        image = MLLMImage(url=CAR)
        test_case = LLMTestCase(
            input=f"What's shown in this image? {image}'",
            expected_output=f"That's an image of a car",
            actual_output=f"That is a car.",
            retrieval_context=[f"Cars are great to look at {image}"],
            context=[f"Cars are great to look at {image}"],
            mcp_servers=[MCPServer(server_name="Test Server")],
        )

        metric = MCPUseMetric()

        results = evaluate([test_case], [metric])

        assert results is not None


class _RecordingJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.prompts = []
        super().__init__("recording-judge")

    def load_model(self):
        return None

    def get_model_name(self):
        return "recording-judge"

    def generate(self, prompt, schema=None):
        self.prompts.append(prompt)
        return schema(
            **{k: (1.0 if k == "score" else "ok") for k in schema.model_fields}
        )

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.mark.parametrize("async_mode", [False, True])
def test_function_tool_calls_are_not_judged_as_mcp_tool_calls(async_mode):
    test_case = LLMTestCase(
        input="Find issue 42",
        actual_output="Found it.",
        tools_called=[
            ToolCall(name="search_issues", type=ToolCallType.MCP),
            ToolCall(name="list_issues"),
            ToolCall(name="my_local_tool"),
        ],
        mcp_servers=[
            MCPServer(
                server_name="GitHub",
                available_tools=[
                    {"name": "search_issues"},
                    {"name": "list_issues"},
                ],
            )
        ],
    )
    judge = _RecordingJudge()
    MCPUseMetric(model=judge, async_mode=async_mode).measure(
        test_case, _show_indicator=False
    )

    assert judge.prompts
    for prompt in judge.prompts:
        primitives_used = prompt[prompt.index("MCP Primitives Used") :]
        assert "search_issues" in primitives_used
        assert "list_issues" in primitives_used
        assert "my_local_tool" not in primitives_used


@pytest.mark.parametrize("async_mode", [False, True])
def test_system_one_eval_does_not_send_function_tool_calls(async_mode):
    test_case = LLMTestCase(
        input="Find issue 42",
        actual_output="Found it.",
        tools_called=[
            ToolCall(name="search_issues", type=ToolCallType.MCP),
            ToolCall(name="list_issues"),
            ToolCall(name="my_local_tool"),
        ],
        mcp_servers=[
            MCPServer(
                server_name="GitHub",
                available_tools=[
                    {"name": "search_issues"},
                    {"name": "list_issues"},
                ],
            )
        ],
    )
    jev = FakeSystemOneModel(answer_fn=answer_everything())
    MCPUseMetric(
        system_one_model=jev, eval_mode="system_one", async_mode=async_mode
    ).measure(test_case, _show_indicator=False)

    assert len(jev.calls) == 1
    state = jev.calls[0][0]
    assert "my_local_tool" not in str(state)
    assert [c["name"] for c in state["mcp_tools_called"]] == [
        "search_issues",
        "list_issues",
    ]
