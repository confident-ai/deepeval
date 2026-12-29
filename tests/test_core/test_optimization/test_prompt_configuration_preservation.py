import pytest
from pydantic import BaseModel

from deepeval.optimizer.algorithms.miprov2.bootstrapper import (
    Demonstration,
    DemonstrationSet,
    render_prompt_with_demonstrations,
)
from deepeval.optimizer.algorithms.simba.proposer import SIMBAProposer
from deepeval.optimizer.types import OptimizationReport, PromptConfiguration
from deepeval.optimizer.utils import (
    _create_prompt,
    _parse_prompt,
    build_prompt_config_snapshots,
    get_best_prompts_from_report,
)
from deepeval.prompt import Prompt
from deepeval.prompt.api import (
    ModelSettings,
    OutputType,
    PromptInterpolationType,
    PromptMessage,
    Tool,
    ToolMode,
)
from tests.test_metrics.system_one_fakes import CannedLLM


class Answer(BaseModel):
    answer: str


def configured_prompt(is_chat):
    kwargs = (
        {
            "messages_template": [
                PromptMessage(role="system", content="Hello {{name}}.")
            ]
        }
        if is_chat
        else {"text_template": "Hello {{name}}."}
    )
    prompt = Prompt(
        **kwargs,
        interpolation_type=PromptInterpolationType.MUSTACHE,
        model_settings=ModelSettings(
            name="configured-model", stop_sequence=["END"]
        ),
        output_type=OutputType.SCHEMA,
        output_schema=Answer,
    )
    prompt.tools = [
        Tool(
            name="lookup",
            description="Find an answer",
            mode=ToolMode.STRICT,
            structured_schema=Answer,
        )
    ]
    return prompt


def restore_best(prompt):
    configuration = PromptConfiguration.new({"main": prompt})
    report = OptimizationReport(
        optimization_id="run",
        best_id=configuration.id,
        accepted_iterations=[],
        pareto_scores={configuration.id: [1.0]},
        parents={configuration.id: None},
        prompt_configurations=build_prompt_config_snapshots(
            {configuration.id: configuration}
        ),
    )
    return get_best_prompts_from_report(report)["main"]


@pytest.mark.parametrize("is_chat", [False, True])
@pytest.mark.parametrize("operation", ["report", "rewrite", "mipro", "simba"])
def test_rebuilt_prompt_preserves_generation_contract(is_chat, operation):
    original = configured_prompt(is_chat)
    if operation == "report":
        rebuilt = restore_best(original)
    elif operation == "rewrite":
        rebuilt = _create_prompt(original, _parse_prompt(original))
    elif operation == "mipro":
        rebuilt = render_prompt_with_demonstrations(
            original,
            DemonstrationSet(
                [Demonstration("Example question", "Example answer")]
            ),
        )
    else:
        rebuilt = SIMBAProposer(CannedLLM()).append_a_demo(
            original, "Example question", "Example answer"
        )

    assert rebuilt.type == original.type
    assert rebuilt.interpolation_type == original.interpolation_type
    assert rebuilt.model_settings == original.model_settings
    assert rebuilt.output_type == OutputType.SCHEMA
    assert rebuilt.output_schema is Answer
    assert rebuilt.tools == original.tools
    rendered = rebuilt.interpolate(name="Ada")
    text = rendered[0]["content"] if is_chat else rendered
    assert "Hello Ada." in text
    if operation in ("mipro", "simba"):
        assert "Example question" in text
        assert "Example answer" in text

    rebuilt.model_settings.stop_sequence.append("OTHER")
    rebuilt.tools[0].description = "Changed"
    assert original.model_settings.stop_sequence == ["END"]
    assert original.tools[0].description == "Find an answer"


def test_report_snapshot_does_not_change_with_original_prompt():
    original = configured_prompt(False)
    configuration = PromptConfiguration.new({"main": original})
    snapshot = build_prompt_config_snapshots({configuration.id: configuration})
    original.text_template = "Changed"
    original.model_settings.stop_sequence.append("OTHER")
    recorded = snapshot[configuration.id].prompts["main"]
    assert recorded.interpolate(name="Ada") == "Hello Ada."
    assert recorded.model_settings.stop_sequence == ["END"]
