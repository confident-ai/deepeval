from deepeval.dataset.expectations import Expectations
import re
import warnings
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    model_validator,
    AliasChoices,
)
from typing import List, Optional, Dict, Literal, Tuple, Union, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum

from deepeval.test_case.llm_test_case import (
    ToolCall,
    ToolCallType,
    MLLMImage,
    RetrievedContextData,
    Audio,
)
from deepeval.test_case.mcp import (
    MCPServer,
    MCPPromptCall,
    MCPResourceCall,
    MCPToolCall,
    normalize_mcp_servers,
    validate_mcp_servers,
)
from deepeval.test_case.llm_test_case import _MLLM_IMAGE_REGISTRY


class MultiTurnParams(Enum):
    ROLE = "role"
    CONTENT = "content"
    PROVIDER_TRANSCRIPT = "provider_transcript"
    AUDIO = "audio"
    METADATA = "metadata"
    TAGS = "tags"
    SCENARIO = "scenario"
    EXPECTED_OUTCOME = "expected_outcome"
    CONTEXT = "context"
    USER_DESCRIPTION = "user_description"
    RETRIEVAL_CONTEXT = "retrieval_context"
    CHATBOT_ROLE = "chatbot_role"
    TOOLS_CALLED = "tools_called"
    EXPECTED_TOOLS = "expected_tools"
    MCP_TOOLS = "mcp_tools_called"
    MCP_RESOURCES = "mcp_resources_called"
    MCP_PROMPTS = "mcp_prompts_called"


def __getattr__(name: str):
    if name == "TurnParams":
        warnings.warn(
            "'TurnParams' is deprecated and will be removed in a future "
            "release. Use 'MultiTurnParams' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return MultiTurnParams
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Turn(BaseModel):
    # Core
    role: Literal["user", "assistant"]
    content: str
    user_id: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("userId", "user_id")
    )
    # Voice
    audio: Optional[Audio] = Field(default=None)
    latency_ms: Optional[float] = Field(
        default=None, validation_alias=AliasChoices("latencyMs", "latency_ms")
    )
    interrupted: Optional[bool] = Field(default=None)
    provider_transcript: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "providerTranscript", "provider_transcript"
        ),
    )
    # RAG & tools
    retrieval_context: Optional[List[Union[str, RetrievedContextData]]] = Field(
        default=None,
        validation_alias=AliasChoices("retrievalContext", "retrieval_context"),
    )
    tools_called: Optional[List[ToolCall]] = Field(
        default=None,
        validation_alias=AliasChoices("toolsCalled", "tools_called"),
    )
    # MCP
    mcp_tools_called: Optional[List[MCPToolCall]] = Field(default=None)
    mcp_resources_called: Optional[List[MCPResourceCall]] = Field(default=None)
    mcp_prompts_called: Optional[List[MCPPromptCall]] = Field(default=None)
    # Metadata
    metadata: Optional[Dict] = Field(
        default=None,
        validation_alias=AliasChoices(
            "metadata", "additionalMetadata", "additional_metadata"
        ),
    )

    def model_dump_for_prompt(self) -> Dict:
        """Return turn data suitable for LLM prompts, without audio bytes."""
        return self.model_dump(exclude={"audio", "provider_transcript"})

    @property
    def additional_metadata(self) -> Optional[Dict]:
        warnings.warn(
            "'additional_metadata' is deprecated. Use 'metadata' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.metadata

    @additional_metadata.setter
    def additional_metadata(self, value: Optional[Dict]):
        warnings.warn(
            "'additional_metadata' is deprecated. Use 'metadata' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.metadata = value

    @property
    def _mcp_tool_calls(self) -> List:
        if self.mcp_tools_called is not None:
            return self.mcp_tools_called
        return [
            tool
            for tool in (self.tools_called or [])
            if tool.type == ToolCallType.MCP
        ]

    @property
    def _mcp_interaction(self) -> bool:
        has_mcp_tools = self.mcp_tools_called is not None or any(
            tool.type == ToolCallType.MCP for tool in (self.tools_called or [])
        )
        return (
            has_mcp_tools
            or self.mcp_resources_called is not None
            or self.mcp_prompts_called is not None
        )

    def __repr__(self):
        attrs = [f"role={self.role!r}", f"content={self.content!r}"]
        if self.audio is not None:
            attrs.append(f"audio={self.audio!r}")
        if self.latency_ms is not None:
            attrs.append(f"latency_ms={self.latency_ms!r}")
        if self.interrupted is not None:
            attrs.append(f"interrupted={self.interrupted!r}")
        if self.provider_transcript is not None:
            attrs.append(f"provider_transcript={self.provider_transcript!r}")
        if self.user_id is not None:
            attrs.append(f"user_id={self.user_id!r}")
        if self.retrieval_context is not None:
            attrs.append(f"retrieval_context={self.retrieval_context!r}")
        if self.tools_called is not None:
            attrs.append(f"tools_called={self.tools_called!r}")
        if self.mcp_tools_called is not None:
            attrs.append(f"mcp_tools_called={self.mcp_tools_called!r}")
        if self.mcp_resources_called is not None:
            attrs.append(f"mcp_resources_called={self.mcp_resources_called!r}")
        if self.mcp_prompts_called is not None:
            attrs.append(f"mcp_prompts_called={self.mcp_prompts_called!r}")
        if self.metadata is not None:
            attrs.append(f"metadata={self.metadata!r}")
        return f"Turn({', '.join(attrs)})"

    @model_validator(mode="before")
    def validate_input(cls, data):
        mcp_tools_called = data.get("mcp_tools_called")
        mcp_prompts_called = data.get("mcp_prompts_called")
        mcp_resources_called = data.get("mcp_resources_called")

        if (
            mcp_tools_called is not None
            or mcp_prompts_called is not None
            or mcp_resources_called is not None
        ):
            from mcp.types import (
                CallToolResult,
                ReadResourceResult,
                GetPromptResult,
            )

            if mcp_tools_called is not None:
                if not isinstance(mcp_tools_called, list) or not all(
                    isinstance(tool_called, MCPToolCall)
                    and isinstance(tool_called.result, CallToolResult)
                    for tool_called in mcp_tools_called
                ):
                    raise TypeError(
                        "The 'tools_called' must be a list of 'MCPToolCall' with result of type 'CallToolResult' from mcp.types"
                    )

            if mcp_resources_called is not None:
                if not isinstance(mcp_resources_called, list) or not all(
                    isinstance(resource_called, MCPResourceCall)
                    and isinstance(resource_called.result, ReadResourceResult)
                    for resource_called in mcp_resources_called
                ):
                    raise TypeError(
                        "The 'resources_called' must be a list of 'MCPResourceCall' with result of type 'ReadResourceResult' from mcp.types"
                    )

            if mcp_prompts_called is not None:
                if not isinstance(mcp_prompts_called, list) or not all(
                    isinstance(prompt_called, MCPPromptCall)
                    and isinstance(prompt_called.result, GetPromptResult)
                    for prompt_called in mcp_prompts_called
                ):
                    raise TypeError(
                        "The 'prompts_called' must be a list of 'MCPPromptCall' with result of type 'GetPromptResult' from mcp.types"
                    )

        return data


_CALL_RECORDING_PATH_DEPRECATION = (
    "'call_recording_path' is deprecated. Use 'audio' instead, e.g. "
    'audio=Audio(url="call.wav").'
)


def _recording_audio(path: Optional[str]) -> Optional[Audio]:
    """The call recording at `path` as `Audio`, or None when there is none.
    A missing file reads as no recording, as `call_recording_path` did."""
    if not path:
        return None
    try:
        return Audio(url=path, mimeType="audio/wav")
    except (FileNotFoundError, ValueError):
        return None


class ConversationalTestCase(BaseModel):
    # Core
    turns: List[Turn]
    # A recording of the whole call. As a stereo WAV (caller on the left
    # channel, agent on the right) voice metrics read who made sound when from
    # it. Kept out of serialization, so it is never sent anywhere.
    audio: Optional[Audio] = Field(default=None, exclude=True)
    # Which channel of a stereo `audio` is the agent; the other is the caller.
    agent_channel: Literal["left", "right"] = Field(
        default="right", exclude=True
    )
    scenario: Optional[str] = Field(default=None)
    context: Optional[List[str]] = Field(default=None)
    name: Optional[str] = Field(default=None)
    # Simulations drive the user from `ConversationalGolden.persona`; this is
    # the flattened text that survives onto the resulting test case.
    user_description: Optional[str] = Field(
        default=None,
        serialization_alias="userDescription",
        validation_alias=AliasChoices("userDescription", "user_description"),
    )
    expected_outcome: Optional[str] = Field(
        default=None,
        serialization_alias="expectedOutcome",
        validation_alias=AliasChoices("expectedOutcome", "expected_outcome"),
    )
    chatbot_role: Optional[str] = Field(
        default=None,
        serialization_alias="chatbotRole",
        validation_alias=AliasChoices("chatbotRole", "chatbot_role"),
    )
    expected_tools: Optional[List[ToolCall]] = Field(
        default=None,
        serialization_alias="expectedTools",
        validation_alias=AliasChoices("expectedTools", "expected_tools"),
    )
    # Metadata
    metadata: Optional[Dict] = Field(
        default=None,
        validation_alias=AliasChoices(
            "metadata", "additionalMetadata", "additional_metadata"
        ),
    )
    comments: Optional[str] = Field(default=None)
    tags: Optional[List[str]] = Field(default=None)
    flaky: bool = Field(default=False)
    expectations: Optional[Expectations] = Field(default=None)
    # Classifier name -> the label, or for a multi_label classifier the
    # exact list of labels, this test case should receive. A classifier only
    # produces a pass/fail verdict when its name is present here.
    expected_labels: Optional[Dict[str, Union[str, List[str]]]] = Field(
        default=None,
        serialization_alias="expectedLabels",
        validation_alias=AliasChoices("expectedLabels", "expected_labels"),
    )
    # MCP
    mcp_servers: Optional[List[MCPServer]] = Field(default=None)
    # Modality flags
    multimodal: bool = False
    voice: bool = False

    _dataset_rank: Optional[int] = PrivateAttr(default=None)
    _dataset_alias: Optional[str] = PrivateAttr(default=None)
    _dataset_id: Optional[str] = PrivateAttr(default=None)
    _dataset_version: Optional[str] = PrivateAttr(default=None)
    # Set when the conversation was simulated into a streamed test run, so
    # evaluating it continues that run's row instead of adding another.
    _stream_uuid: Optional[str] = PrivateAttr(default=None)

    @property
    def additional_metadata(self) -> Optional[Dict]:
        warnings.warn(
            "'additional_metadata' is deprecated. Use 'metadata' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.metadata

    @additional_metadata.setter
    def additional_metadata(self, value: Optional[Dict]):
        warnings.warn(
            "'additional_metadata' is deprecated. Use 'metadata' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.metadata = value

    def model_copy(self, *, update=None, deep: bool = False):
        if update and "call_recording_path" in update:
            warnings.warn(
                _CALL_RECORDING_PATH_DEPRECATION,
                DeprecationWarning,
                stacklevel=2,
            )
            update = dict(update)
            path = update.pop("call_recording_path")
            update.setdefault("audio", _recording_audio(path))
            if update["audio"] is not None:
                update.setdefault("voice", True)
        return super().model_copy(update=update, deep=deep)

    @property
    def call_recording_path(self) -> Optional[str]:
        warnings.warn(
            _CALL_RECORDING_PATH_DEPRECATION, DeprecationWarning, stacklevel=2
        )
        if self.audio is None or not self.audio.local:
            return None
        return self.audio.url

    @call_recording_path.setter
    def call_recording_path(self, value: Optional[str]):
        warnings.warn(
            _CALL_RECORDING_PATH_DEPRECATION, DeprecationWarning, stacklevel=2
        )
        self.audio = _recording_audio(value)
        if self.audio is not None:
            self.voice = True

    @model_validator(mode="after")
    def set_is_voice(self):
        if self.voice is True:
            return self
        if self.audio is not None:
            self.voice = True
            return self
        if self.turns:
            for turn in self.turns:
                if turn.audio is not None:
                    self.voice = True
                    break
        return self

    @model_validator(mode="after")
    def set_is_multimodal(self):
        import re

        if self.multimodal is True:
            return self

        pattern = r"\[DEEPEVAL:(?:IMAGE|PDF):(.*?)\]"
        if self.scenario:
            if re.search(pattern, self.scenario) is not None:
                self.multimodal = True
                return self
        if self.expected_outcome:
            if re.search(pattern, self.expected_outcome) is not None:
                self.multimodal = True
                return self
        if self.user_description:
            if re.search(pattern, self.user_description) is not None:
                self.multimodal = True
                return self
        if self.context and any(re.search(pattern, c) for c in self.context):
            self.multimodal = True
            return self
        if self.turns:
            for turn in self.turns:
                if re.search(pattern, turn.content) is not None:
                    self.multimodal = True
                    return self
                if turn.retrieval_context is not None:
                    self.multimodal = self.multimodal or any(
                        re.search(
                            pattern,
                            (
                                c.context
                                if isinstance(c, RetrievedContextData)
                                else c
                            ),
                        )
                        for c in turn.retrieval_context
                        if isinstance(c, (RetrievedContextData, str))
                    )

        return self

    @model_validator(mode="before")
    def validate_input(cls, data):
        if "call_recording_path" in data:
            warnings.warn(
                _CALL_RECORDING_PATH_DEPRECATION,
                DeprecationWarning,
                stacklevel=2,
            )
            path = data.pop("call_recording_path")
            if data.get("audio") is None:
                data["audio"] = _recording_audio(path)
        turns = data.get("turns")
        context = data.get("context")
        mcp_servers = data.get("mcp_servers")

        if len(turns) == 0:
            raise TypeError("'turns' must not be empty")

        # Ensure `context` is None or a list of strings
        if context is not None:
            if not isinstance(context, list) or not all(
                isinstance(item, (str, RetrievedContextData))
                for item in context
            ):
                raise TypeError(
                    "'context' must be None or a list of strings or RetrievedContextData"
                )

        if mcp_servers is not None:
            if isinstance(mcp_servers, list):
                mcp_servers = normalize_mcp_servers(mcp_servers)
                data["mcp_servers"] = mcp_servers
            validate_mcp_servers(mcp_servers)

        copied_turns = []
        for turn in turns:
            if isinstance(turn, Turn):
                copied_turns.append(deepcopy(turn))
            elif isinstance(turn, dict):
                try:
                    copied_turns.append(Turn.model_validate(turn))
                except Exception as e:
                    raise TypeError(f"Invalid dict for Turn: {turn} ({e})")
            else:
                raise TypeError(
                    f"'turns' must be a list of Turn or dict, got {type(turn)}"
                )

        data["turns"] = copied_turns

        return data

    def _get_images_mapping(self) -> Dict[str, MLLMImage]:
        pattern = r"\[DEEPEVAL:(?:IMAGE|PDF):(.*?)\]"
        image_ids = set()

        def extract_ids_from_string(s: Optional[str]) -> None:
            """Helper to extract image IDs from a string."""
            if s is not None and isinstance(s, str):
                matches = re.findall(pattern, s)
                image_ids.update(matches)

        def extract_ids_from_list(
            lst: Optional[Sequence[Union[str, RetrievedContextData]]],
        ) -> None:
            if lst is not None:
                for item in lst:
                    extract_ids_from_string(
                        item.context
                        if isinstance(item, RetrievedContextData)
                        else item
                    )

        extract_ids_from_string(self.scenario)
        extract_ids_from_string(self.expected_outcome)
        extract_ids_from_list(self.context)
        extract_ids_from_string(self.user_description)
        for turn in self.turns:
            extract_ids_from_string(turn.content)
            extract_ids_from_list(turn.retrieval_context)

        images_mapping = {}
        for img_id in image_ids:
            if img_id in _MLLM_IMAGE_REGISTRY:
                images_mapping[img_id] = _MLLM_IMAGE_REGISTRY[img_id]

        return images_mapping if len(images_mapping) > 0 else None
