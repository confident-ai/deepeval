import {
  Expectations,
  ExpectationsOptions,
  resolveExpectations,
} from "@/dataset/expectations";
import { Audio } from "@/test-case/audio";
import { ToolCall, RetrievedContextData } from "@/test-case/llm-test-case";
import {
  checkIfMultimodal,
  extractImageIdsFromList,
  extractImageIdsFromString,
  MLLM_IMAGE_REGISTRY,
  MLLMImage,
} from "@/test-case/mllm-image";
import {
  MCPServer,
  MCPToolCall,
  MCPResourceCall,
  MCPPromptCall,
  validateMcpServers,
  validateMcpCalls,
} from "@/test-case/mcp";

export function omitFields(
  source: object,
  names: string[],
): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(source).filter(([name]) => !names.includes(name)),
  );
}

export enum MultiTurnParams {
  ROLE = "role",
  CONTENT = "content",
  METADATA = "metadata",
  TAGS = "tags",
  SCENARIO = "scenario",
  EXPECTED_OUTCOME = "expectedOutcome",
  CONTEXT = "context",
  USER_DESCRIPTION = "userDescription",
  RETRIEVAL_CONTEXT = "retrievalContext",
  CHATBOT_ROLE = "chatbotRole",
  TOOLS_CALLED = "toolsCalled",
  EXPECTED_TOOLS = "expectedTools",
  MCP_TOOLS = "mcpToolsCalled",
  MCP_RESOURCES = "mcpResourcesCalled",
  MCP_PROMPTS = "mcpPromptsCalled",
}

/** @deprecated Use {@link MultiTurnParams} instead. */
export { MultiTurnParams as TurnParams };

export class Turn {
  role: "user" | "assistant";
  content: string;
  userId?: string;
  /** What was spoken: the user's speech, or the agent's reply. */
  audio?: Audio;
  /** How long the agent took to start replying. */
  latencyMs?: number;
  /** Whether the user cut this turn off. */
  interrupted?: boolean;
  /** The voice platform's own transcript of this turn. */
  providerTranscript?: string;
  retrievalContext?: (string | RetrievedContextData)[];
  toolsCalled?: ToolCall[];
  mcpToolsCalled?: MCPToolCall[];
  mcpResourcesCalled?: MCPResourceCall[];
  mcpPromptsCalled?: MCPPromptCall[];
  metadata?: Record<string, any>;

  constructor(params: {
    role: "user" | "assistant";
    content: string;
    userId?: string;
    audio?: Audio;
    latencyMs?: number;
    interrupted?: boolean;
    providerTranscript?: string;
    retrievalContext?: (string | RetrievedContextData)[];
    toolsCalled?: ToolCall[];
    mcpToolsCalled?: MCPToolCall[];
    mcpResourcesCalled?: MCPResourceCall[];
    mcpPromptsCalled?: MCPPromptCall[];
    metadata?: Record<string, any>;
    /** @deprecated Use `metadata` instead. */
    additionalMetadata?: Record<string, any>;
  }) {
    this.role = params.role;
    this.content = params.content;
    this.userId = params.userId;
    this.audio = params.audio;
    this.latencyMs = params.latencyMs;
    this.interrupted = params.interrupted;
    this.providerTranscript = params.providerTranscript;
    this.retrievalContext = params.retrievalContext;
    this.toolsCalled = params.toolsCalled;
    this.mcpToolsCalled = params.mcpToolsCalled;
    this.mcpResourcesCalled = params.mcpResourcesCalled;
    this.mcpPromptsCalled = params.mcpPromptsCalled;
    this.metadata = params.metadata ?? params.additionalMetadata;
    this.validate();
  }

  /** @deprecated Use {@link metadata} instead. */
  get additionalMetadata(): Record<string, any> | undefined {
    return this.metadata;
  }

  set additionalMetadata(value: Record<string, any> | undefined) {
    this.metadata = value;
  }

  /** Leaves out `audio`, so it never ends up in a prompt or an upload. */
  toJSON(): Record<string, unknown> {
    return omitFields(this, ["audio"]);
  }

  private validate(): void {
    if (this.retrievalContext != null) {
      if (
        !Array.isArray(this.retrievalContext) ||
        !this.retrievalContext.every(
          (s) => typeof s === "string" || s instanceof RetrievedContextData,
        )
      ) {
        throw new TypeError(
          "'retrievalContext' must be undefined or an array of strings or RetrievedContextData",
        );
      }
    }
    if (this.toolsCalled != null) {
      if (
        !Array.isArray(this.toolsCalled) ||
        !this.toolsCalled.every((t) => t instanceof ToolCall)
      ) {
        throw new TypeError(
          "'toolsCalled' must be undefined or an array of ToolCall",
        );
      }
    }
    validateMcpCalls(this);
  }
}

export class ConversationalTestCase {
  expectations?: Expectations;
  turns: Turn[];
  /**
   * A recording of the whole call, which is never uploaded. Voice metrics read
   * who spoke when from a stereo one, with a channel for each side.
   */
  audio?: Audio;
  /** Which channel of a stereo `audio` is the agent. */
  agentChannel: "left" | "right" = "right";
  chatbotRole?: string;
  scenario?: string;
  userDescription?: string;
  expectedOutcome?: string;
  expectedTools?: ToolCall[];
  context?: string[];
  mcpServers?: MCPServer[];
  name?: string;
  metadata?: Record<string, any>;
  comments?: string;
  tags?: string[];
  /**
   * Classifier name to the label it should give this test case, or for a
   * multi-label classifier, the exact list of labels.
   */
  expectedLabels?: Record<string, string | string[]>;
  multimodal: boolean = false;
  /** Set for you when the test case or any of its turns has audio. */
  voice: boolean = false;
  /** A flaky test case reports its failures without failing the run. */
  flaky: boolean = false;
  _datasetRank?: number;
  _datasetAlias?: string;
  _datasetId?: string;

  constructor(params: {
    expectations?: Expectations | ExpectationsOptions;
    turns: Turn[];
    audio?: Audio;
    agentChannel?: "left" | "right";
    chatbotRole?: string;
    scenario?: string;
    userDescription?: string;
    expectedOutcome?: string;
    expectedTools?: ToolCall[];
    context?: string[];
    mcpServers?: MCPServer[];
    name?: string;
    metadata?: Record<string, any>;
    /** @deprecated Use `metadata` instead. */
    additionalMetadata?: Record<string, any>;
    comments?: string;
    tags?: string[];
    expectedLabels?: Record<string, string | string[]>;
    multimodal?: boolean;
    voice?: boolean;
    flaky?: boolean;
    _datasetRank?: number;
    _datasetAlias?: string;
    _datasetId?: string;
  }) {
    this.expectations = resolveExpectations(params.expectations);
    this.turns = params.turns;
    this.audio = params.audio;
    this.agentChannel = params.agentChannel ?? "right";
    this.chatbotRole = params.chatbotRole;
    this.scenario = params.scenario;
    this.userDescription = params.userDescription;
    this.expectedOutcome = params.expectedOutcome;
    this.expectedTools = params.expectedTools;
    this.context = params.context;
    this.mcpServers = params.mcpServers;
    this.name = params.name;
    this.metadata = params.metadata ?? params.additionalMetadata;
    this.comments = params.comments;
    this.tags = params.tags;
    this.expectedLabels = params.expectedLabels;
    this.voice =
      params.voice ||
      this.audio != null ||
      (this.turns ?? []).some((turn) => turn.audio != null);
    this.multimodal = params.multimodal ?? this.detectMultimodal();
    this.flaky = params.flaky ?? false;
    this._datasetRank = params._datasetRank;
    this._datasetAlias = params._datasetAlias;
    this._datasetId = params._datasetId;
    this.validate();
  }

  /** @deprecated Use {@link metadata} instead. */
  get additionalMetadata(): Record<string, any> | undefined {
    return this.metadata;
  }

  set additionalMetadata(value: Record<string, any> | undefined) {
    this.metadata = value;
  }

  /** Leaves out the recording, so it's never uploaded. */
  toJSON(): Record<string, unknown> {
    return omitFields(this, ["audio", "agentChannel"]);
  }

  public getImagesMapping(): Record<string, MLLMImage> | undefined {
    const ids = new Set<string>();

    extractImageIdsFromString(this.scenario, ids);
    extractImageIdsFromString(this.expectedOutcome, ids);
    extractImageIdsFromString(this.userDescription, ids);
    extractImageIdsFromList(this.context, ids);

    if (this.turns) {
      this.turns.forEach((turn) => {
        extractImageIdsFromString(turn.content, ids);
        extractImageIdsFromList(
          turn.retrievalContext?.map((c) =>
            typeof c === "string" ? c : c.context,
          ),
          ids,
        );
      });
    }

    if (ids.size === 0) return undefined;

    const mapping: Record<string, MLLMImage> = {};
    ids.forEach((id) => {
      const img = MLLM_IMAGE_REGISTRY.get(id);
      if (img) mapping[id] = img;
    });

    return mapping;
  }

  /** Auto-detect multimodality from image slugs in the fields/turns (mirrors Python). */
  private detectMultimodal(): boolean {
    const has = (s?: string) => s != null && checkIfMultimodal(s);
    if (
      has(this.scenario) ||
      has(this.expectedOutcome) ||
      has(this.userDescription)
    ) {
      return true;
    }
    for (const turn of this.turns ?? []) {
      if (checkIfMultimodal(turn.content)) return true;
      if (
        turn.retrievalContext?.some((c) =>
          checkIfMultimodal(typeof c === "string" ? c : c.context),
        )
      ) {
        return true;
      }
    }
    return false;
  }

  private validate(): void {
    if (!this.turns || this.turns.length === 0) {
      throw new TypeError("'turns' must not be empty");
    }
    if (this.context != null) {
      if (
        !Array.isArray(this.context) ||
        !this.context.every((s) => typeof s === "string")
      ) {
        throw new TypeError(
          "'context' must be undefined or an array of strings",
        );
      }
    }
    if (this.mcpServers != null) {
      validateMcpServers(this.mcpServers);
    }
  }
}
