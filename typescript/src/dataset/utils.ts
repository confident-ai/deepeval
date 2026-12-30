import { Expectations } from "@/dataset/expectations";
import { Golden, ConversationalGolden } from "@/dataset/golden";
import { Persona, personaFromRecord } from "@/dataset/persona";
import {
  LLMTestCase,
  ConversationalTestCase,
  MCPPromptCall,
  MCPResourceCall,
  MCPToolCall,
  RetrievedContextData,
  ToolCall,
  ToolCallType,
} from "@/test-case";
import { Turn } from "@/test-case";
import { turnTexts } from "@/test-case/conversational-test-case";
import { retrievedTexts } from "@/test-case/llm-test-case";
import { serializeImagesMapping } from "@/test-case/mllm-image";

/**
 * Single source of truth for how a list-valued cell is flattened into a single
 * csv/jsonl cell. Every save path joins on it and every load path splits on it.
 * Matches Python's `DELIMITER`. A list that can't be split back is written as JSON.
 */
export const DELIMITER = "|";

/** Local-time `YYYYMMDD_HHMMSS`, matching Python's default file name. */
export function fileTimestamp(): string {
  const now = new Date();
  const pad = (value: number) => String(value).padStart(2, "0");
  return (
    `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}` +
    `_${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
  );
}

export function convertTestCasesToGoldens(testCases: LLMTestCase[]): Golden[] {
  const goldens: Golden[] = [];
  for (const testCase of testCases) {
    const llmTestCase = testCase as LLMTestCase;
    goldens.push(
      new Golden({
        input: llmTestCase.input,
        actualOutput: llmTestCase.actualOutput,
        expectations: llmTestCase.expectations,
        expectedOutput: llmTestCase.expectedOutput,
        context: llmTestCase.context,
        retrievalContext: llmTestCase.retrievalContext,
        toolsCalled: llmTestCase.toolsCalled,
        expectedTools: llmTestCase.expectedTools,
        tokenCost: llmTestCase.tokenCost,
        inputTokenCount: llmTestCase.inputTokenCount,
        outputTokenCount: llmTestCase.outputTokenCount,
        additionalMetadata: llmTestCase.metadata,
        name: llmTestCase.name,
        comments: llmTestCase.comments,
        tags: llmTestCase.tags,
        expectedLabels: llmTestCase.expectedLabels,
      }),
    );
  }
  return goldens;
}

export function convertGoldensToTestCases(
  goldens: Golden[],
  alias?: string,
  datasetId?: string,
  datasetVersion?: string,
): LLMTestCase[] {
  return goldens.map((golden, index) => {
    return createLLMTestCase({
      input: golden.input,
      actualOutput: golden.actualOutput,
      expectations: golden.expectations,
      expectedOutput: golden.expectedOutput,
      context: golden.context,
      retrievalContext: golden.retrievalContext,
      metadata: golden.additionalMetadata,
      toolsCalled: golden.toolsCalled,
      expectedTools: golden.expectedTools,
      tokenCost: golden.tokenCost,
      inputTokenCount: golden.inputTokenCount,
      outputTokenCount: golden.outputTokenCount,
      name: golden.name,
      comments: golden.comments,
      tags: golden.tags,
      expectedLabels: golden.expectedLabels,
      _datasetRank: index,
      _datasetAlias: alias,
      _datasetId: datasetId,
      _datasetVersion: datasetVersion,
    });
  });
}

export function convertConvoTestCasesToConvoGoldens(
  testCases: ConversationalTestCase[],
): ConversationalGolden[] {
  return testCases.map((testCase) => {
    if (!testCase.scenario) {
      throw new Error(
        "Please provide a scenario in your 'ConversationalTestCase' to convert it to a 'ConversationalGolden'.",
      );
    }
    return new ConversationalGolden({
      scenario: testCase.scenario,
      turns: testCase.turns,
      expectations: testCase.expectations,
      expectedOutcome: testCase.expectedOutcome,
      expectedTools: testCase.expectedTools,
      // A test case only carries the flattened text, so rebuild it as a
      // persona rather than tripping the `userDescription` deprecation.
      persona: testCase.userDescription
        ? new Persona({ characteristics: testCase.userDescription })
        : undefined,
      context: testCase.context,
      additionalMetadata: testCase.metadata,
      name: testCase.name,
      comments: testCase.comments,
      tags: testCase.tags,
      expectedLabels: testCase.expectedLabels,
    });
  });
}

export function convertConvoGoldensToConvoTestCases(
  goldens: ConversationalGolden[],
  alias?: string,
  datasetId?: string,
  datasetVersion?: string,
): ConversationalTestCase[] {
  return goldens.map((golden, index) => {
    return createConversationalTestCase({
      turns: golden.turns,
      scenario: golden.scenario,
      userDescription: golden.userDescription,
      expectations: golden.expectations,
      expectedOutcome: golden.expectedOutcome,
      expectedTools: golden.expectedTools,
      context: golden.context,
      name: golden.name,
      metadata: golden.additionalMetadata,
      comments: golden.comments,
      tags: golden.tags,
      expectedLabels: golden.expectedLabels,
      _datasetRank: index,
      _datasetAlias: alias,
      _datasetId: datasetId,
      _datasetVersion: datasetVersion,
    });
  });
}

function createLLMTestCase(params: {
  expectations?: Expectations;
  input: string;
  actualOutput?: string;
  expectedOutput?: string;
  context?: string[];
  retrievalContext?: (string | RetrievedContextData)[];
  metadata?: Record<string, any>;
  toolsCalled?: ToolCall[];
  expectedTools?: ToolCall[];
  comments?: string;
  reasoning?: string;
  tokenCost?: number;
  inputTokenCount?: number;
  outputTokenCount?: number;
  completionTime?: number;
  name?: string;
  tags?: string[];
  expectedLabels?: Record<string, string | string[]>;
  _datasetRank?: number;
  _datasetAlias?: string;
  _datasetId?: string;
  _datasetVersion?: string;
}): LLMTestCase {
  return new LLMTestCase(params);
}

function createConversationalTestCase(params: {
  expectations?: Expectations;
  turns?: Turn[];
  chatbotRole?: string;
  scenario?: string;
  userDescription?: string;
  expectedOutcome?: string;
  expectedTools?: ToolCall[];
  context?: string[];
  name?: string;
  metadata?: Record<string, any>;
  comments?: string;
  tags?: string[];
  expectedLabels?: Record<string, string | string[]>;
  _datasetRank?: number;
  _datasetAlias?: string;
  _datasetId?: string;
  _datasetVersion?: string;
}): ConversationalTestCase {
  return new ConversationalTestCase({
    ...params,
    turns: params.turns || [],
  });
}

export function trimAndLoadJson(jsonString: string): any {
  try {
    return JSON.parse(jsonString);
  } catch (_error) {
    const cleanedString = jsonString
      .replace(/^[\s\uFEFF\xA0\n\r]+|[\s\uFEFF\xA0\n\r]+$/g, "")
      .replace(/\\'/g, "'")
      .replace(/\\"/g, '"');
    try {
      return JSON.parse(cleanedString);
    } catch (innerError) {
      throw new Error(`Failed to parse JSON: ${innerError}`);
    }
  }
}

/**
 * Goldens on Confident AI have nowhere to keep these, and it rejects a whole
 * push over one of them. `userDescription` carries the persona's text.
 */
const LOCAL_ONLY_GOLDEN_FIELDS = ["id", "name", "persona", "expectedLabels"];

const withoutUnset = (model: object): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(model).filter(([, value]) => value != null),
  );

/** Everything in a golden that Confident AI stores, images included. */
export function serializeGoldenForApi(
  golden: Golden | ConversationalGolden,
): Record<string, unknown> {
  const { expectations } = golden;
  const shared = {
    ...golden,
    expectations: expectations && {
      must: expectations.must,
      mustNot: expectations.mustNot,
    },
    expectedTools: golden.expectedTools?.map(withoutUnset),
  };
  const body: Record<string, unknown> =
    golden instanceof ConversationalGolden
      ? {
          ...shared,
          turns: golden.turns?.map((turn) =>
            withoutUnset({
              ...turn.toJSON(),
              retrievalContext: retrievedTexts(turn.retrievalContext),
              toolsCalled: turn.toolsCalled?.map(withoutUnset),
            }),
          ),
          imagesMapping: serializeImagesMapping([
            golden.scenario,
            golden.expectedOutcome,
            golden.userDescription,
            ...(golden.context ?? []),
            ...turnTexts(golden.turns),
          ]),
        }
      : {
          ...shared,
          retrievalContext: retrievedTexts(golden.retrievalContext),
          toolsCalled: golden.toolsCalled?.map(withoutUnset),
          imagesMapping: serializeImagesMapping([
            golden.input,
            golden.actualOutput,
            golden.expectedOutput,
            ...(golden.context ?? []),
            ...(retrievedTexts(golden.retrievalContext) ?? []),
          ]),
        };
  return Object.fromEntries(
    Object.entries(withoutUnset(body)).filter(
      ([field]) =>
        !field.startsWith("_") && !LOCAL_ONLY_GOLDEN_FIELDS.includes(field),
    ),
  );
}

/** Build a golden from what Confident AI returns for one. */
export function goldenFromApi(
  data: Record<string, any>,
  multiTurn = data.scenario != null,
): Golden | ConversationalGolden {
  const shared = {
    id: data.id,
    context: data.context ?? undefined,
    additionalMetadata: data.additionalMetadata ?? undefined,
    comments: data.comments ?? undefined,
    name: data.name ?? undefined,
    sourceFiles: data.sourceFiles ?? undefined,
    tags: data.tags ?? undefined,
    customColumnKeyValues: data.customColumnKeyValues ?? undefined,
    expectations: data.expectations ?? undefined,
  };
  if (multiTurn) {
    return new ConversationalGolden({
      ...shared,
      scenario: data.scenario,
      expectedOutcome: data.expectedOutcome ?? undefined,
      expectedTools: parseToolCalls(data.expectedTools),
      // Confident AI stores the flattened string, so rebuild the persona
      // instead of tripping the deprecation warning.
      persona: data.userDescription
        ? new Persona({ characteristics: data.userDescription })
        : undefined,
      turns: data.turns ? parseTurns(data.turns) : undefined,
    });
  }
  return new Golden({
    ...shared,
    input: data.input,
    actualOutput: data.actualOutput ?? undefined,
    expectedOutput: data.expectedOutput ?? undefined,
    retrievalContext: reconstructRetrievalContext(data.retrievalContext),
    toolsCalled: parseToolCalls(data.toolsCalled),
    expectedTools: parseToolCalls(data.expectedTools),
    tokenCost: data.tokenCost ?? undefined,
    inputTokenCount: data.inputTokenCount ?? undefined,
    outputTokenCount: data.outputTokenCount ?? undefined,
    sourceFile: data.sourceFile ?? undefined,
  });
}

/** Splits on `delimiter`, without the spaces around items or empty ones. */
export const parseDelimited = (
  str: string | null | undefined,
  delimiter = DELIMITER,
): string[] => {
  if (!str) return [];
  return str
    .split(delimiter)
    .map((s) => s.trim())
    .filter(Boolean);
};

export const safeJsonParse = <T>(
  text: string | null | undefined,
  fallback: T,
): T => {
  try {
    return text ? JSON.parse(text) : fallback;
  } catch {
    return fallback;
  }
};

/** Keeps a `RetrievedContextData`'s source on disk. Matches Python's marker. */
const RETRIEVED_CONTEXT_MARKER =
  /^deepeval_source=([\s\S]*?),deepeval_context=([\s\S]*)$/;

export function serializeRetrievalContext(
  retrievalContext: (string | RetrievedContextData)[] | undefined,
): string[] | undefined {
  return retrievalContext?.map((item) =>
    item instanceof RetrievedContextData
      ? `deepeval_source=${item.source},deepeval_context=${item.context}`
      : item,
  );
}

/** The list a cell holds as JSON, if that's what it holds. */
function parseJsonList(text: string): string[] | undefined {
  if (!text.startsWith("[")) return undefined;
  const parsed = safeJsonParse<unknown>(text, undefined);
  return Array.isArray(parsed) && parsed.every((x) => typeof x === "string")
    ? parsed
    : undefined;
}

function joinList(items: string[], delimiter: string): string {
  const joined = items.join(delimiter);
  const isAmbiguous =
    items.some((item) => item === "" || item.includes(delimiter)) ||
    parseJsonList(joined) !== undefined;
  return isAmbiguous ? JSON.stringify(items) : joined;
}

/** For a csv or jsonl cell, which holds one string rather than a list. */
export function joinRetrievalContext(
  retrievalContext: (string | RetrievedContextData)[] | undefined,
  delimiter = DELIMITER,
): string | undefined {
  const items = serializeRetrievalContext(retrievalContext);
  return items && joinList(items, delimiter);
}

/** For a csv or jsonl cell, which holds one string rather than a list. */
export function joinContext(
  context: string[] | undefined,
  delimiter = DELIMITER,
): string | undefined {
  return context && joinList(context, delimiter);
}

/** Drops unset fields, as Python's `exclude_none` model dump does. */
export function serializeModels(
  models: object[] | undefined,
): Record<string, unknown>[] | undefined {
  if (!models || models.length === 0) return undefined;
  return models.map(withoutUnset);
}

export function formatTurns(turns: Turn[]): string {
  return JSON.stringify(
    turns.map((turn) => ({
      role: turn.role,
      content: turn.content,
      user_id: turn.userId ?? null,
      latency_ms: turn.latencyMs ?? null,
      interrupted: turn.interrupted ?? null,
      provider_transcript: turn.providerTranscript ?? null,
      retrieval_context:
        serializeRetrievalContext(turn.retrievalContext) ?? null,
      tools_called: serializeModels(turn.toolsCalled) ?? null,
      mcp_tools_called: serializeModels(turn.mcpToolsCalled) ?? null,
      mcp_resources_called: serializeModels(turn.mcpResourcesCalled) ?? null,
      mcp_prompts_called: serializeModels(turn.mcpPromptsCalled) ?? null,
      metadata: turn.metadata ?? null,
    })),
  );
}

export function reconstructRetrievalContext(
  retrievalContext: unknown,
): (string | RetrievedContextData)[] | undefined {
  if (retrievalContext == null) return undefined;
  if (!Array.isArray(retrievalContext)) {
    throw new TypeError(
      "Expected 'retrievalContext' to be an array, a delimited string, or null.",
    );
  }
  return retrievalContext.map((item) => {
    if (typeof item !== "string") {
      // What one becomes in JSON.
      return typeof item?.context === "string" &&
        typeof item.source === "string"
        ? new RetrievedContextData(item)
        : item;
    }
    const match = RETRIEVED_CONTEXT_MARKER.exec(item);
    return match
      ? new RetrievedContextData({ source: match[1], context: match[2] })
      : item;
  });
}

/** Read a key, falling back to its camelCase spelling. */
export function pickKey(record: Record<string, unknown>, key: string): unknown {
  const value = record[key];
  if (value !== undefined) return value;
  return record[key.replace(/_([a-z])/g, (_m, c: string) => c.toUpperCase())];
}

/** A file has null for what isn't set. */
const textOf = (record: Record<string, unknown>, key: string) =>
  (pickKey(record, key) ?? undefined) as string | undefined;

export function parseStringList(
  value: unknown,
  delimiter: string,
): string[] | undefined {
  if (value == null) return undefined;
  if (Array.isArray(value)) return value as string[];
  if (typeof value === "string")
    return value ? (parseJsonList(value) ?? value.split(delimiter)) : [];
  throw new TypeError(
    "Expected a list field to be an array, a delimited string, or null.",
  );
}

function parseOptionalNumber(
  value: unknown,
  wholeNumber = false,
): number | undefined {
  if (value == null || value === "") return undefined;
  const parsed = Number(value);
  if (
    !Number.isFinite(parsed) ||
    parsed < 0 ||
    (wholeNumber && !Number.isInteger(parsed))
  ) {
    throw new TypeError(
      wholeNumber
        ? "Expected a non-negative whole number."
        : "Expected a non-negative number.",
    );
  }
  return parsed;
}

export function parseToolCalls(value: unknown): ToolCall[] | undefined {
  if (value == null) return undefined;
  const raw = typeof value === "string" ? trimAndLoadJson(value) : value;
  if (!Array.isArray(raw)) {
    throw new TypeError("Expected a JSON string or an array of tool calls.");
  }
  return raw.map((tool) => {
    if (tool instanceof ToolCall) return tool;
    if (tool == null || typeof tool !== "object") {
      throw new TypeError("Each tool call must be an object with a 'name'.");
    }
    const t = tool as Record<string, unknown>;
    if (typeof t.name !== "string") {
      throw new TypeError("Each tool call must have a string 'name'.");
    }
    return new ToolCall({
      name: t.name,
      description: t.description as string | undefined,
      type: t.type as ToolCallType | undefined,
      reasoning: t.reasoning as string | undefined,
      output: t.output,
      inputParameters: pickKey(t, "input_parameters") as
        | Record<string, any>
        | undefined,
      turn: typeof t.turn === "number" ? t.turn : undefined,
    });
  });
}

/** @deprecated The same as `parseToolCalls()`. */
export const parseExpectedTools = parseToolCalls;

function parseMcpCalls<T>(
  value: unknown,
  field: string,
  make: (raw: any) => T,
): T[] | undefined {
  if (value == null) return undefined;
  if (!Array.isArray(value)) {
    throw new TypeError(`Expected '${field}' to be an array.`);
  }
  return value.map(make);
}

export function parseTurns(value: unknown): Turn[] {
  const raw = typeof value === "string" ? trimAndLoadJson(value) : value;
  if (!Array.isArray(raw)) {
    throw new TypeError("Expected a JSON string or an array of turns.");
  }
  return raw.map((turn, index) => {
    if (turn instanceof Turn) return turn;
    if (turn == null || typeof turn !== "object") {
      throw new TypeError(`Turn at index ${index} is not an object.`);
    }
    const t = turn as Record<string, unknown>;
    if (t.role !== "user" && t.role !== "assistant") {
      throw new TypeError(`Turn at index ${index} is missing a valid 'role'.`);
    }
    if (typeof t.content !== "string") {
      throw new TypeError(
        `Turn at index ${index} is missing a valid 'content'.`,
      );
    }
    return new Turn({
      role: t.role,
      content: t.content,
      userId: textOf(t, "user_id"),
      latencyMs: (pickKey(t, "latency_ms") ?? undefined) as number | undefined,
      interrupted: (t.interrupted ?? undefined) as boolean | undefined,
      providerTranscript: textOf(t, "provider_transcript"),
      retrievalContext: reconstructRetrievalContext(
        pickKey(t, "retrieval_context"),
      ),
      toolsCalled: parseToolCalls(pickKey(t, "tools_called")),
      mcpToolsCalled: parseMcpCalls(
        pickKey(t, "mcp_tools_called"),
        "mcpToolsCalled",
        (c) => new MCPToolCall(c),
      ),
      mcpResourcesCalled: parseMcpCalls(
        pickKey(t, "mcp_resources_called"),
        "mcpResourcesCalled",
        (c) => new MCPResourceCall(c),
      ),
      mcpPromptsCalled: parseMcpCalls(
        pickKey(t, "mcp_prompts_called"),
        "mcpPromptsCalled",
        (c) => new MCPPromptCall(c),
      ),
      metadata: (t.metadata ?? pickKey(t, "additional_metadata")) as
        | Record<string, any>
        | undefined,
    });
  });
}

export interface GoldenKeyNames {
  expectations?: string;
  input: string;
  actualOutput: string;
  expectedOutput: string;
  context: string;
  retrievalContext: string;
  toolsCalled: string;
  expectedTools: string;
  tokenCost?: string;
  inputTokenCount?: string;
  outputTokenCount?: string;
  comments: string;
  name: string;
  sourceFile: string;
  sourceFiles?: string;
  tags?: string;
  expectedLabels?: string;
  additionalMetadata: string;
  customColumnKeyValues: string;
  scenario: string;
  turns: string;
  expectedOutcome: string;
  userDescription: string;
  persona: string;
}

export const DEFAULT_GOLDEN_KEY_NAMES: GoldenKeyNames = {
  expectations: "expectations",
  input: "input",
  actualOutput: "actual_output",
  expectedOutput: "expected_output",
  context: "context",
  retrievalContext: "retrieval_context",
  toolsCalled: "tools_called",
  expectedTools: "expected_tools",
  tokenCost: "token_cost",
  inputTokenCount: "input_token_count",
  outputTokenCount: "output_token_count",
  comments: "comments",
  name: "name",
  sourceFile: "source_file",
  sourceFiles: "source_files",
  tags: "tags",
  expectedLabels: "expected_labels",
  additionalMetadata: "additional_metadata",
  customColumnKeyValues: "custom_column_key_values",
  scenario: "scenario",
  turns: "turns",
  expectedOutcome: "expected_outcome",
  userDescription: "user_description",
  persona: "persona",
};

/** A record carrying a truthy `scenario` becomes a `ConversationalGolden`. */
export function goldenFromRecord(
  record: Record<string, unknown>,
  keys: GoldenKeyNames,
  delimiters: { context: string; retrievalContext: string },
): Golden | ConversationalGolden {
  const expectations = parseExpectations(
    pickKey(record, keys.expectations ?? "expectations"),
  );
  const context = parseStringList(
    pickKey(record, keys.context),
    delimiters.context,
  );
  const comments = textOf(record, keys.comments);
  const name = textOf(record, keys.name);
  const additionalMetadata = (pickKey(record, keys.additionalMetadata) ??
    undefined) as Record<string, any> | undefined;
  const customColumnKeyValues = (pickKey(record, keys.customColumnKeyValues) ??
    undefined) as Record<string, string> | undefined;

  const labels = {
    sourceFiles: parseStringList(
      pickKey(record, keys.sourceFiles ?? "source_files"),
      DELIMITER,
    ),
    tags: parseStringList(pickKey(record, keys.tags ?? "tags"), DELIMITER),
    expectedLabels: (pickKey(
      record,
      keys.expectedLabels ?? "expected_labels",
    ) ?? undefined) as Record<string, string | string[]> | undefined,
  };

  const scenario = pickKey(record, keys.scenario);
  if (scenario) {
    const turns = pickKey(record, keys.turns);
    const persona = personaFromRecord(pickKey(record, keys.persona));
    return new ConversationalGolden({
      expectations,
      scenario: String(scenario),
      turns: turns ? parseTurns(turns) : [],
      expectedOutcome: textOf(record, keys.expectedOutcome),
      expectedTools: parseToolCalls(pickKey(record, keys.expectedTools)),
      persona,
      userDescription: persona
        ? undefined
        : textOf(record, keys.userDescription),
      context,
      comments,
      name,
      additionalMetadata,
      customColumnKeyValues,
      ...labels,
    });
  }

  return new Golden({
    expectations,
    input: pickKey(record, keys.input) as string,
    actualOutput: textOf(record, keys.actualOutput),
    expectedOutput: textOf(record, keys.expectedOutput),
    context,
    retrievalContext: reconstructRetrievalContext(
      parseStringList(
        pickKey(record, keys.retrievalContext),
        delimiters.retrievalContext,
      ),
    ),
    toolsCalled: parseToolCalls(pickKey(record, keys.toolsCalled)),
    expectedTools: parseToolCalls(pickKey(record, keys.expectedTools)),
    tokenCost: parseOptionalNumber(
      keys.tokenCost ? pickKey(record, keys.tokenCost) : undefined,
    ),
    inputTokenCount: parseOptionalNumber(
      keys.inputTokenCount ? pickKey(record, keys.inputTokenCount) : undefined,
      true,
    ),
    outputTokenCount: parseOptionalNumber(
      keys.outputTokenCount
        ? pickKey(record, keys.outputTokenCount)
        : undefined,
      true,
    ),
    additionalMetadata,
    customColumnKeyValues,
    comments,
    name,
    sourceFile: textOf(record, keys.sourceFile),
    ...labels,
  });
}

/** For a file, with the names Python reads. */
export function serializeExpectations(
  expectations: Expectations | undefined,
): Record<string, unknown> | null {
  if (!expectations) return null;
  const { must, mustNot, model, evalMode } = expectations.toJSON();
  return { must, must_not: mustNot, model, eval_mode: evalMode };
}

/** From a file, which either SDK can have written. */
export function parseExpectations(value: unknown): Expectations | undefined {
  if (!value) return undefined;
  const { must_not, eval_mode, ...rest } = (
    typeof value === "string" ? trimAndLoadJson(value) : value
  ) as Record<string, any>;
  return new Expectations({
    ...rest,
    must: rest.must ?? undefined,
    mustNot: rest.mustNot ?? must_not ?? undefined,
    evalMode: rest.evalMode ?? eval_mode,
  });
}
