def test_community_metrics_are_exported():
    from deepeval.metrics.community import (
        AgentLoopDetectionMetric,
        ToolPermissionMetric,
    )

    assert AgentLoopDetectionMetric.__name__ == "AgentLoopDetectionMetric"
    assert ToolPermissionMetric.__name__ == "ToolPermissionMetric"
