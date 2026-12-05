"""Integration test for MCP support in assert_test and evaluate.

This tests that MCP tool calls are correctly classified when using
assert_test() and evaluate() with test cases that have mcp_servers set.
The tests mock process_mcp_servers to verify it's called in the entry points.
"""
from __future__ import annotations

import sys
from unittest.mock import patch
from deepeval import assert_test, evaluate
from deepeval.test_case import LLMTestCase, ToolCall, MCPServer
from deepeval.metrics import ExactMatchMetric


def test_assert_test_calls_process_mcp_servers():
    """Test that assert_test calls process_mcp_servers when mcp_servers is set."""
    mcp_server = MCPServer(
        server_name="test-server",
        available_tools=[{"name": "mcp_tool", "description": "MCP tool", "parameters": {}}]
    )
    
    test_case = LLMTestCase(
        input="test input",
        actual_output="test output",
        expected_output="test output",
        tools_called=[ToolCall(name="mcp_tool", description="MCP tool", parameters={})],
        mcp_servers=[mcp_server]
    )
    
    # Mock process_mcp_servers to verify it's called
    with patch("deepeval.evaluate.evaluate.process_mcp_servers") as mock_process:
        mock_process.return_value = None
        
        # Use ExactMatchMetric which doesn't require an LLM
        metric = ExactMatchMetric()
        
        assert_test(test_case=test_case, metrics=[metric])
        
        # Verify process_mcp_servers was called
        mock_process.assert_called_once()
        args, kwargs = mock_process.call_args
        assert len(args[0]) == 1
        assert args[0][0] is test_case
        assert args[1] is test_case.mcp_servers
        print("✓ assert_test calls process_mcp_servers")


def test_assert_test_without_mcp_servers():
    """Test that assert_test doesn't call process_mcp_servers when not needed."""
    test_case = LLMTestCase(
        input="test input",
        actual_output="test output",
        expected_output="test output",
        tools_called=[ToolCall(name="regular_tool", description="Regular tool", parameters={})],
    )
    
    with patch("deepeval.evaluate.evaluate.process_mcp_servers") as mock_process:
        mock_process.return_value = None
        
        metric = ExactMatchMetric()
        
        assert_test(test_case=test_case, metrics=[metric])
        
        # process_mcp_servers should not be called when no mcp_servers
        mock_process.assert_not_called()
        print("✓ assert_test doesn't call process_mcp_servers when not needed")


# evaluate tests are skipped on Windows due to pre-existing cache locking issue
# (portalocker shared locks fail on Windows - pre-existing bug)
if sys.platform != "win32":
    from deepeval.evaluate.execute import e2e as e2e_module
    
    def test_evaluate_calls_process_mcp_servers():
        """Test that evaluate calls process_mcp_servers when mcp_servers is set."""
        mcp_server = MCPServer(
            server_name="test-server",
            available_tools=[{"name": "mcp_tool", "description": "MCP tool", "parameters": {}}]
        )
        
        test_case = LLMTestCase(
            input="test input",
            actual_output="test output",
            expected_output="test output",
            tools_called=[ToolCall(name="mcp_tool", description="MCP tool", parameters={})],
            mcp_servers=[mcp_server]
        )
        
        # Mock process_mcp_servers to verify it's called
        with patch("deepeval.evaluate.execute.e2e.process_mcp_servers") as mock_process:
            mock_process.return_value = None
            
            # Use ExactMatchMetric which doesn't require an LLM
            from deepeval.metrics import ExactMatchMetric
            metric = ExactMatchMetric()
            
            evaluate(test_cases=[test_case], metrics=[metric])
            
            # Verify process_mcp_servers was called
            mock_process.assert_called_once()
            args, kwargs = mock_process.call_args
            assert len(args[0]) == 1
            assert args[0][0] is test_case
            assert args[1] is None  # evaluate passes None as mcp_servers
            print("✓ evaluate calls process_mcp_servers")
    
    
    def test_evaluate_without_mcp_servers():
        """Test that evaluate doesn't call process_mcp_servers when not needed."""
        test_case = LLMTestCase(
            input="test input",
            actual_output="test output",
            expected_output="test output",
            tools_called=[ToolCall(name="regular_tool", description="Regular tool", parameters={})],
        )
        
        with patch("deepeval.evaluate.execute.e2e.process_mcp_servers") as mock_process:
            mock_process.return_value = None
            
            from deepeval.metrics import ExactMatchMetric
            metric = ExactMatchMetric()
            
            evaluate(test_cases=[test_case], metrics=[metric])
            
            # process_mcp_servers should not be called when no mcp_servers
            mock_process.assert_not_called()
            print("✓ evaluate doesn't call process_mcp_servers when not needed")


if __name__ == "__main__":
    test_assert_test_calls_process_mcp_servers()
    test_assert_test_without_mcp_servers()
    if sys.platform != "win32":
        test_evaluate_calls_process_mcp_servers()
        test_evaluate_without_mcp_servers()
    print("\nAll MCP integration tests passed!")