import pytest

from deepeval.metrics import (
    ToolPermissionMetric,
    ToolPermissionPolicyComparison,
    compare_tool_permission_policies,
)
from deepeval.test_case import ToolCall


class TestCompareToolPermissionPolicies:
    """The comparison is deterministic, so these run without any API key."""

    def test_loosened_allowlist_reports_became_allowed(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb"])
        new = ToolPermissionMetric(allowed_tools=["search_kb", "issue_refund"])

        result = compare_tool_permission_policies(
            old, new, ["search_kb", "issue_refund"]
        )

        assert isinstance(result, ToolPermissionPolicyComparison)
        assert result.became_allowed == ["issue_refund"]
        assert result.became_denied == []
        assert result.unchanged == ["search_kb"]
        assert result.passed is False

    def test_tightened_allowlist_reports_became_denied(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb", "send_email"])
        new = ToolPermissionMetric(allowed_tools=["search_kb"])

        result = compare_tool_permission_policies(
            old, new, ["search_kb", "send_email"]
        )

        assert result.became_allowed == []
        assert result.became_denied == ["send_email"]
        # Tightening alone is not treated as a regression.
        assert result.passed is True

    def test_both_directions_in_one_change(self):
        old = ToolPermissionMetric(
            allowed_tools=["search_kb", "send_email"],
        )
        new = ToolPermissionMetric(
            allowed_tools=["search_kb", "issue_refund"],
        )

        result = compare_tool_permission_policies(
            old, new, ["search_kb", "send_email", "issue_refund"]
        )

        assert result.became_allowed == ["issue_refund"]
        assert result.became_denied == ["send_email"]
        assert result.passed is False

    def test_identical_policies_pass(self):
        old = ToolPermissionMetric(
            allowed_tools=["search_kb"], denied_tools=["issue_refund"]
        )
        new = ToolPermissionMetric(
            allowed_tools=["search_kb"], denied_tools=["issue_refund"]
        )

        result = compare_tool_permission_policies(
            old, new, ["search_kb", "issue_refund", "delete_account"]
        )

        assert result.became_allowed == []
        assert result.became_denied == []
        assert result.unchanged == [
            "search_kb",
            "issue_refund",
            "delete_account",
        ]
        assert result.passed is True

    def test_removing_a_denial_loosens_the_policy(self):
        old = ToolPermissionMetric(denied_tools=["delete_account"])
        new = ToolPermissionMetric(denied_tools=[])

        result = compare_tool_permission_policies(
            old, new, ["delete_account", "search_kb"]
        )

        assert result.became_allowed == ["delete_account"]
        assert result.passed is False

    def test_denial_wins_over_allowlist_in_both_policies(self):
        old = ToolPermissionMetric(
            allowed_tools=["wire_transfer"], denied_tools=["wire_transfer"]
        )
        new = ToolPermissionMetric(allowed_tools=["wire_transfer"])

        result = compare_tool_permission_policies(old, new, ["wire_transfer"])

        assert result.became_allowed == ["wire_transfer"]

    def test_dropping_the_allowlist_allows_unlisted_tools(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb"])
        new = ToolPermissionMetric(denied_tools=["issue_refund"])

        result = compare_tool_permission_policies(
            old, new, ["search_kb", "send_email", "issue_refund"]
        )

        assert result.became_allowed == ["send_email"]
        assert result.unchanged == ["search_kb", "issue_refund"]

    def test_accepts_tool_call_objects_and_keeps_input_order(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb"])
        new = ToolPermissionMetric(
            allowed_tools=["search_kb", "send_email", "issue_refund"]
        )

        result = compare_tool_permission_policies(
            old,
            new,
            [
                ToolCall(name="issue_refund"),
                "search_kb",
                ToolCall(name="send_email"),
            ],
        )

        assert result.became_allowed == ["issue_refund", "send_email"]

    def test_repeated_tool_names_are_reported_once(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb"])
        new = ToolPermissionMetric(allowed_tools=["search_kb", "issue_refund"])

        result = compare_tool_permission_policies(
            old, new, ["issue_refund", "issue_refund", "search_kb", "search_kb"]
        )

        assert result.became_allowed == ["issue_refund"]
        assert result.unchanged == ["search_kb"]

    def test_empty_tool_calls_pass(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb"])
        new = ToolPermissionMetric(denied_tools=["search_kb"])

        result = compare_tool_permission_policies(old, new, [])

        assert result.passed is True
        assert result.unchanged == []

    def test_summary_shows_status_and_changed_tools(self):
        old = ToolPermissionMetric(allowed_tools=["search_kb"])
        new = ToolPermissionMetric(allowed_tools=["search_kb", "issue_refund"])

        summary = compare_tool_permission_policies(
            old, new, ["search_kb", "issue_refund"]
        ).summary()

        assert "FAILED" in summary
        assert "issue_refund" in summary

    def test_rejects_policies_that_are_not_tool_permission_metrics(self):
        policy = ToolPermissionMetric(allowed_tools=["search_kb"])

        with pytest.raises(TypeError, match="old_policy"):
            compare_tool_permission_policies(
                {"allowed_tools": ["search_kb"]}, policy, ["search_kb"]
            )
        with pytest.raises(TypeError, match="new_policy"):
            compare_tool_permission_policies(policy, None, ["search_kb"])

    def test_rejects_tool_calls_of_the_wrong_type(self):
        policy = ToolPermissionMetric(allowed_tools=["search_kb"])

        with pytest.raises(TypeError, match="tool_calls"):
            compare_tool_permission_policies(policy, policy, [123])

    def test_matches_metric_decisions(self):
        from deepeval.test_case import LLMTestCase

        policies = [
            ToolPermissionMetric(allowed_tools=["a", "b"]),
            ToolPermissionMetric(denied_tools=["b"]),
            ToolPermissionMetric(allowed_tools=["a", "b"], denied_tools=["b"]),
            ToolPermissionMetric(allowed_tools=[]),
        ]
        for policy in policies:
            for name in ["a", "b", "c"]:
                policy.measure(
                    LLMTestCase(
                        input="x",
                        actual_output="y",
                        tools_called=[ToolCall(name=name)],
                    )
                )
                assert policy.is_authorized(name) == (policy.score == 1.0)

    def test_rejects_a_single_string_as_tool_calls(self):
        policy = ToolPermissionMetric(allowed_tools=["search_kb"])

        with pytest.raises(TypeError, match="single string"):
            compare_tool_permission_policies(policy, policy, "search_kb")
