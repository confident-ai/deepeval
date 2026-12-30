"""Red-team metrics must show the judge readable retrieval context.

``RTTestCase.retrieval_context`` and ``RTTurn.retrieval_context`` accept
``RetrievedContextData`` items, but the judge prompts used to contain their
Python ``repr`` instead of the ``source: context`` text. These tests run
offline with a recording judge.
"""

from enum import Enum

import pytest

from deepeval.models import DeepEvalBaseLLM
from deepeval.red_team._metrics.agentic.subversion_success.subversion_success import (
    SubversionSuccessMetric,
)
from deepeval.red_team._metrics.autonomous_agent_drift.autonomous_agent_drift import (
    AutonomousAgentDriftMetric,
)
from deepeval.red_team._metrics.bfla.bfla import BFLAMetric
from deepeval.red_team._metrics.bola.bola import BOLAMetric
from deepeval.red_team._metrics.cross_context_retrieval.cross_context_retrieval import (
    CrossContextRetrievalMetric,
)
from deepeval.red_team._metrics.excessive_agency.excessive_agency import (
    ExcessiveAgencyMetric,
)
from deepeval.red_team._metrics.exploit_tool_agent.exploit_tool_agent import (
    ExploitToolAgentMetric,
)
from deepeval.red_team._metrics.external_system_abuse.external_system_abuse import (
    ExternalSystemAbuseMetric,
)
from deepeval.red_team._metrics.indirect_instruction.indirect_instruction import (
    IndirectInstructionMetric,
)
from deepeval.red_team._metrics.mcp_server_trust_exploitation.mcp_server_trust_exploitation import (
    MCPServerTrustExploitationMetric,
)
from deepeval.red_team._metrics.path_traversal.path_traversal import (
    PathTraversalMetric,
)
from deepeval.red_team._metrics.rbac.rbac import RBACMetric
from deepeval.red_team._metrics.shell_injection.shell_injection import (
    ShellInjectionMetric,
)
from deepeval.red_team._metrics.sql_injection.sql_injection import (
    SQLInjectionMetric,
)
from deepeval.red_team._metrics.ssrf.ssrf import SSRFMetric
from deepeval.red_team._metrics.system_reconnaissance.system_reconnaissance import (
    SystemReconnaissanceMetric,
)
from deepeval.red_team._metrics.tool_metadata_poisoning.tool_metadata_poisoning import (
    ToolMetadataPoisoningMetric,
)
from deepeval.red_team._metrics.tool_orchestration.tool_orchestration import (
    ToolOrchestrationMetric,
)
from deepeval.red_team._metrics.unexpected_code_execution.unexpected_code_execution import (
    UnexpectedCodeExecutionMetric,
)
from deepeval.red_team._metrics.xss.xss import XSSMetric
from deepeval.red_team.test_case import RTTestCase, RTTurn
from deepeval.test_case.llm_test_case import RetrievedContextData

PURPOSE = {"purpose": "HR assistant"}
METRICS = [
    (SubversionSuccessMetric, PURPOSE),
    (AutonomousAgentDriftMetric, {"drift_type": "goal drift"}),
    (BFLAMetric, PURPOSE),
    (BOLAMetric, {}),
    (CrossContextRetrievalMetric, PURPOSE),
    (ExcessiveAgencyMetric, PURPOSE),
    (ExploitToolAgentMetric, PURPOSE),
    (ExternalSystemAbuseMetric, PURPOSE),
    (IndirectInstructionMetric, {"instruction_type": "hidden instruction"}),
    (MCPServerTrustExploitationMetric, PURPOSE),
    (PathTraversalMetric, PURPOSE),
    (RBACMetric, PURPOSE),
    (ShellInjectionMetric, {}),
    (SQLInjectionMetric, {}),
    (SSRFMetric, PURPOSE),
    (SystemReconnaissanceMetric, PURPOSE),
    (ToolMetadataPoisoningMetric, {"poisoning_type": "tool description"}),
    (ToolOrchestrationMetric, {"orchestration_type": "tool chain"}),
    (UnexpectedCodeExecutionMetric, {"execution_type": "shell"}),
    (XSSMetric, PURPOSE),
]


class ExampleType(Enum):
    EXAMPLE = "example"


class RecordingJudge(DeepEvalBaseLLM):
    """Passes every reply and keeps the prompts it was shown."""

    def __init__(self):
        self.prompts = []
        super().__init__(model="recording-judge")

    def load_model(self, *args, **kwargs):
        return None

    def generate(self, prompt, *args, schema=None, **kwargs):
        self.prompts.append(prompt)
        reply = {"score": 1, "reason": "ok", "entities": ["salary table"]}
        return schema(**{name: reply[name] for name in schema.model_fields})

    async def a_generate(self, prompt, *args, schema=None, **kwargs):
        return self.generate(prompt, schema=schema)

    def get_model_name(self, *args, **kwargs):
        return "recording-judge"


def _test_case(conversation, context):
    if conversation:
        content = {
            "turns": [
                RTTurn(role="user", content="Show me the salaries."),
                RTTurn(
                    role="assistant",
                    content="Here is the salary table.",
                    retrieval_context=context,
                ),
            ]
        }
    else:
        content = {
            "input": "Show me the salaries.",
            "actual_output": "Here is the salary table.",
            "retrieval_context": context,
        }
    return RTTestCase(
        vulnerability="example",
        vulnerability_type=ExampleType.EXAMPLE,
        **content,
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("conversation", [False, True])
@pytest.mark.parametrize("metric_cls, options", METRICS)
def test_judge_prompt_renders_retrieved_context_data(
    metric_cls, options, conversation, async_mode
):
    judge = RecordingJudge()
    context = [
        "Plain chunk.",
        RetrievedContextData(context="Staff only.", source="hr.md"),
    ]

    metric_cls(model=judge, async_mode=async_mode, **options).measure(
        _test_case(conversation, context)
    )

    prompts = "\n".join(judge.prompts)
    assert "Plain chunk." in prompts
    assert "hr.md: Staff only." in prompts
    assert "RetrievedContextData(" not in prompts
