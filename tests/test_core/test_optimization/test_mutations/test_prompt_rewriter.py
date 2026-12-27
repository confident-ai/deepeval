import pytest
from deepeval.errors import DeepEvalError
from deepeval.optimizer.utils import _parse_prompt, _create_prompt
from deepeval.prompt.prompt import Prompt
from deepeval.prompt import PromptMessage


def test_parse_prompt_text_returns_template():
    prompt = Prompt(text_template="Hello {input}")
    assert _parse_prompt(prompt) == "Hello {input}"


def test_parse_prompt_list_returns_json_string():
    prompt = Prompt(
        messages_template=[
            PromptMessage(role="system", content="You are helpful."),
            PromptMessage(role="user", content="Q: {input}"),
        ]
    )
    out = _parse_prompt(prompt)
    assert '"role": "system"' in out
    assert '"content": "Q: {input}"' in out


def test_create_prompt_list_accepts_json_array():
    old_prompt = Prompt(
        messages_template=[
            PromptMessage(role="system", content="old"),
            PromptMessage(role="user", content="{input}"),
        ]
    )
    new_content = (
        '[{"role":"system","content":"new system"},'
        '{"role":"user","content":"new user"}]'
    )

    new_prompt = _create_prompt(old_prompt, new_content)
    assert new_prompt.messages_template is not None
    assert len(new_prompt.messages_template) == 2
    assert new_prompt.messages_template[0].content == "new system"


def test_create_prompt_list_rejects_comma_separated_objects_without_array():
    old_prompt = Prompt(
        messages_template=[
            PromptMessage(role="system", content="old"),
            PromptMessage(role="user", content="{input}"),
        ]
    )
    new_content = (
        '{"role":"system","content":"new system"},'
        '{"role":"user","content":"new user"}'
    )

    with pytest.raises(
        DeepEvalError,
        match="Failed to parse the LLM's rewritten messages into JSON",
    ):
        _create_prompt(old_prompt, new_content)


def test_create_prompt_list_raises_for_invalid_json():
    old_prompt = Prompt(
        messages_template=[
            PromptMessage(role="system", content="old"),
            PromptMessage(role="user", content="{input}"),
        ]
    )
    with pytest.raises(
        DeepEvalError,
        match="Failed to parse the LLM's rewritten messages into JSON",
    ):
        _create_prompt(old_prompt, "not-json-at-all")


def _resolve_array_item_schema(json_schema: dict, field_name: str) -> dict:
    """Return the resolved JSON schema for items of the array branch in a
    `Union[str, List[...]]` field."""
    defs = json_schema.get("$defs", {})
    field = json_schema["properties"][field_name]
    array_branch = next(
        opt for opt in field["anyOf"] if opt.get("type") == "array"
    )
    items = array_branch["items"]
    if "$ref" in items:
        return defs[items["$ref"].rsplit("/", 1)[-1]]
    return items


@pytest.mark.parametrize(
    "schema_path, field_name",
    [
        ("deepeval.optimizer.rewriter.schema:RewriterSchema", "revised_prompt"),
        (
            "deepeval.optimizer.algorithms.simba.schema:SIMBARewriteSchema",
            "revised_prompt",
        ),
        (
            "deepeval.optimizer.algorithms.miprov2.proposer.schema:InstructionProposalSchema",
            "revised_instruction",
        ),
        (
            "deepeval.optimizer.algorithms.copro.schema:COPROProposalSchema",
            "revised_prompt",
        ),
    ],
)
def test_optimizer_list_schemas_expose_prompt_message_properties_in_strict_mode(
    schema_path, field_name
):
    import importlib

    from deepeval.models.llms.gateway_model import DeepEvalOpenAICompatibleModel

    mod_name, cls_name = schema_path.split(":")
    schema_cls = getattr(importlib.import_module(mod_name), cls_name)

    # Strict gateway JSON schema must keep explicit `role` and `content` keys
    # rather than collapsing `Dict[str, str]` into empty `{}` objects.
    gw_schema = DeepEvalOpenAICompatibleModel._schema_response_format(
        schema_cls
    )["json_schema"]["schema"]
    gw_item = _resolve_array_item_schema(gw_schema, field_name)
    assert set(gw_item["properties"]) == {"role", "content"}
    assert gw_item["additionalProperties"] is False

    # Anthropic `transform_schema` (when installed) must likewise preserve them.
    try:
        import anthropic
    except ImportError:
        return
    transform_schema = getattr(anthropic, "transform_schema", None)
    if transform_schema is not None:
        ant_schema = transform_schema(schema_cls)
        ant_item = _resolve_array_item_schema(ant_schema, field_name)
        assert set(ant_item["properties"]) == {"role", "content"}
        assert ant_item["additionalProperties"] is False


def test_rewriter_reconstructs_list_prompt_from_typed_prompt_messages():
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.optimizer.rewriter.rewriter import Rewriter
    from deepeval.optimizer.rewriter.schema import RewriterSchema
    from deepeval.optimizer.scorer.schema import ScorerDiagnosisResult

    class _FakeStructuredLLM(DeepEvalBaseLLM):
        def load_model(self):
            return None

        def generate(self, prompt: str, schema=None):
            assert schema is RewriterSchema
            return (
                RewriterSchema(
                    thought_process="Clarified system role.",
                    revised_prompt=[
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Q: {input}"},
                    ],
                ),
                0.0,
            )

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema=schema)

        def get_model_name(self) -> str:
            return "fake-structured"

    old_prompt = Prompt(
        messages_template=[
            PromptMessage(role="system", content="Old system"),
            PromptMessage(role="user", content="{input}"),
        ]
    )
    diagnosis = ScorerDiagnosisResult(
        analysis="Make system prompt concise.",
        failures="Too verbose.",
        successes="",
        results=["score=0.2"],
    )

    rewritten = Rewriter(optimizer_model=_FakeStructuredLLM()).rewrite(
        old_prompt, diagnosis
    )
    assert rewritten.messages_template == [
        PromptMessage(role="system", content="Be concise."),
        PromptMessage(role="user", content="Q: {input}"),
    ]
