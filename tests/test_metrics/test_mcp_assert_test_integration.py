"""Integration test for MCP support in assert_test and evaluate.

This tests that MCP tool calls are correctly classified when using
assert_test() and evaluate() with test cases that have mcp_servers set.
"""
from __future__ import annotations

from deepeval.test_case import LLMTestCase, ToolCall, MCPServer
from deepeval.test_case.utils import process_mcp_servers


def test_process_mcp_servers_classifies_tools():
    """Test that process_mcp_servers correctly classifies MCP tool calls."""
    mcp_server = MCPServer(
        server_name="test-server",
        available_tools=[{"name": "mcp_tool", "description": "MCP tool", "parameters": {}}]
    )
    
    test_case = LLMTestCase(
        input="test input",
        actual_output="test output",
        tools_called=[ToolCall(name="mcp_tool", description="MCP tool", parameters={})],
        mcp_servers=[mcp_server]
    )
    
    # Before processing, the tool should be FUNCTION type
    assert test_case.tools_called[0].type.name == "FUNCTION", "Tool should start as FUNCTION"
    
    # Process MCP servers - this is now called in assert_test and evaluate paths
    process_mcp_servers([test_case], None)
    
    # After processing, the tool should be MCP type
    assert test_case.tools_called[0].type.name == "MCP", "Tool should be classified as MCP"
    print("✓ process_mcp_servers correctly classifies MCP tool calls")


def test_process_mcp_servers_with_conversational_test_case():
    """Test that process_mcp_servers works with ConversationalTestCase."""
    from deepeval.test_case import ConversationalTestCase, Turn
    
    mcp_server = MCPServer(
        server_name="test-server",
        available_tools=[{"name": "mcp_tool", "description": "MCP tool", "parameters": {}}]
    )
    
    test_case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="test input"),
            Turn(role="assistant", content="test output", tools_called=[
                ToolCall(name="mcp_tool", description="MCP tool", parameters={})
            ])
        ],
        mcp_servers=[mcp_server]
    )
    
    # Before processing, the tool should be FUNCTION type
    assert test_case.turns[1].tools_called[0].type.name == "FUNCTION", "Tool should start as FUNCTION"
    
    # Process MCP servers
    process_mcp_servers([test_case], None)
    
    # After processing, the tool should be MCP type
    assert test_case.turns[1].tools_called[0].type.name == "MCP", "Tool should be classified as MCP"
    print("✓ process_mcp_servers works with ConversationalTestCase")


def test_process_mcp_servers_with_expected_tools():
    """Test that process_mcp_servers also classifies expected_tools."""
    mcp_server = MCPServer(
        server_name="test-server",
        available_tools=[{"name": "mcp_tool", "description": "MCP tool", "parameters": {}}]
    )
    
    test_case = LLMTestCase(
        input="test input",
        actual_output="test output",
        tools_called=[ToolCall(name="mcp_tool", description="MCP tool", parameters={})],
        expected_tools=[ToolCall(name="mcp_tool", description="MCP tool", parameters={})],
        mcp_servers=[mcp_server]
    )
    
    # Before processing, both should be FUNCTION type
    assert test_case.tools_called[0].type.name == "FUNCTION"
    assert test_case.expected_tools[0].type.name == "FUNCTION"
    
    # Process MCP servers
    process_mcp_servers([test_case], None)
    
    # After processing, both should be MCP type
    assert test_case.tools_called[0].type.name == "MCP"
    assert test_case.expected_tools[0].type.name == "MCP"
    print("✓ process_mcp_servers classifies both tools_called and expected_tools")


def test_process_mcp_servers_no_servers():
    """Test that process_mcp_servers handles test cases without mcp_servers."""
    test_case = LLMTestCase(
        input="test input",
        actual_output="test output",
        tools_called=[ToolCall(name="regular_tool", description="Regular tool", parameters={})],
    )
    
    # Should not raise an error
    process_mcp_servers([test_case], None)
    
    # Tool should remain FUNCTION
    assert test_case.tools_called[0].type.name == "FUNCTION"
    print("✓ process_mcp_servers handles test cases without mcp_servers")


if __name__ == "__main__":
    test_process_mcp_servers_classifies_tools()
    test_process_mcp_servers_with_conversational_test_case()
    test_process_mcp_servers_with_expected_tools()
    test_process_mcp_servers_no_servers()
    print("\nAll MCP process_mcp_servers tests passed!")