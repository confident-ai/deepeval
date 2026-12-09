from langchain_core.tools import BaseTool

from deepeval.integrations.langchain import tool


def test_tool_without_parentheses():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    assert isinstance(add, BaseTool)
    assert add.invoke({"a": 1, "b": 2}) == 3


def test_tool_with_parentheses():
    @tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    assert isinstance(add, BaseTool)
    assert add.invoke({"a": 1, "b": 2}) == 3


def test_tool_with_name():
    @tool("add_numbers")
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    assert isinstance(add, BaseTool)
    assert add.name == "add_numbers"
    assert add.invoke({"a": 1, "b": 2}) == 3
