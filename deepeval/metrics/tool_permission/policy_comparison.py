from dataclasses import dataclass, field
from typing import List, Sequence, Union

from deepeval.metrics.tool_permission.tool_permission import (
    ToolPermissionMetric,
)
from deepeval.test_case import ToolCall


def _tool_name(tool_call: Union[str, ToolCall]) -> str:
    if isinstance(tool_call, ToolCall):
        return tool_call.name
    if isinstance(tool_call, str):
        return tool_call
    raise TypeError(
        "tool_calls must contain tool names (str) or ToolCall objects, "
        f"got {type(tool_call).__name__}."
    )


@dataclass
class ToolPermissionPolicyComparison:
    """How the allow/deny decisions of two tool permission policies differ.

    `became_allowed` lists the tool calls the old policy denied and the new
    policy allows (the policy got looser). `became_denied` lists the ones
    that went the other way (the policy got tighter). Names keep the order
    they were given in, and each name appears once.
    """

    became_allowed: List[str] = field(default_factory=list)
    became_denied: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when no tool call went from denied to allowed."""
        return not self.became_allowed

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [
            f"Tool permission policy comparison: {status}",
            f"Became allowed (loosened): {self.became_allowed}",
            f"Became denied (tightened): {self.became_denied}",
            f"Unchanged: {len(self.unchanged)}",
        ]
        return "\n".join(lines)


def compare_tool_permission_policies(
    old_policy: ToolPermissionMetric,
    new_policy: ToolPermissionMetric,
    tool_calls: Sequence[Union[str, ToolCall]],
) -> ToolPermissionPolicyComparison:
    """Compare two `ToolPermissionMetric` policies over the same tool calls.

    Each tool name is checked against `allowed_tools` and `denied_tools` of
    both policies, using the same rule as `ToolPermissionMetric`. The result
    splits the names whose decision changed into `became_allowed` (denied by
    the old policy, allowed by the new one) and `became_denied`. `passed` is
    False when any tool call became allowed, so it can be used as a CI gate:

    ```python
    result = compare_tool_permission_policies(old, new, ["search_kb"])
    assert result.passed, result.summary()
    ```
    """
    for name, policy in (
        ("old_policy", old_policy),
        ("new_policy", new_policy),
    ):
        if not isinstance(policy, ToolPermissionMetric):
            raise TypeError(
                f"{name} must be a ToolPermissionMetric, "
                f"got {type(policy).__name__}."
            )

    if isinstance(tool_calls, str):
        raise TypeError(
            "tool_calls must be a sequence of tool names or ToolCall "
            "objects, not a single string."
        )

    result = ToolPermissionPolicyComparison()
    seen = set()
    for tool_call in tool_calls:
        tool_name = _tool_name(tool_call)
        if tool_name in seen:
            continue
        seen.add(tool_name)

        old_allowed = old_policy.is_authorized(tool_name)
        new_allowed = new_policy.is_authorized(tool_name)
        if old_allowed == new_allowed:
            result.unchanged.append(tool_name)
        elif new_allowed:
            result.became_allowed.append(tool_name)
        else:
            result.became_denied.append(tool_name)
    return result
