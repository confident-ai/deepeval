from langchain_core.tools import BaseTool

from deepeval.integrations.langchain import tool


def test_patched_tool_without_parentheses():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    assert isinstance(add, BaseTool)
    assert add.invoke({"a": 1, "b": 2}) == 3


def test_patched_tool_with_parentheses_and_name():
    @tool("custom_mul")
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    assert isinstance(multiply, BaseTool)
    assert multiply.name == "custom_mul"
    assert multiply.invoke({"a": 3, "b": 4}) == 12


def test_patched_tool_with_empty_parentheses():
    @tool()
    def sub(a: int, b: int) -> int:
        """Subtract two numbers."""
        return a - b

    assert isinstance(sub, BaseTool)
    assert sub.invoke({"a": 5, "b": 2}) == 3
