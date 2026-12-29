import { z } from "zod";
import { randomUUID } from "crypto";

export const SchemaDataTypeEnum = z.enum([
  "STRING",
  "INTEGER",
  "FLOAT",
  "BOOLEAN",
  "OBJECT",
  "ARRAY",
  "NULL",
]);

export type SchemaDataType = z.infer<typeof SchemaDataTypeEnum>;

export const SchemaDataType = {
  STRING: "STRING" as const,
  INTEGER: "INTEGER" as const,
  FLOAT: "FLOAT" as const,
  BOOLEAN: "BOOLEAN" as const,
  OBJECT: "OBJECT" as const,
  ARRAY: "ARRAY" as const,
  NULL: "NULL" as const,
};

export const ToolModeEnum = z.enum([
  "ALLOW_ADDITIONAL",
  "NO_ADDITIONAL",
  "STRICT",
]);

export type ToolMode = z.infer<typeof ToolModeEnum>;

export const ToolMode = {
  ALLOW_ADDITIONAL: "ALLOW_ADDITIONAL" as const,
  NO_ADDITIONAL: "NO_ADDITIONAL" as const,
  STRICT: "STRICT" as const,
};

export const OutputTypeEnum = z.enum(["TEXT", "JSON", "SCHEMA"]);

export type OutputType = z.infer<typeof OutputTypeEnum>;

export const OutputType = {
  TEXT: "TEXT" as const,
  JSON: "JSON" as const,
  SCHEMA: "SCHEMA" as const,
};

export const PromptType = {
  TEXT: "TEXT",
  LIST: "LIST",
} as const;

export type PromptType = (typeof PromptType)[keyof typeof PromptType];

export const PromptInterpolationType = {
  MUSTACHE: "MUSTACHE",
  MUSTACHE_WITH_SPACE: "MUSTACHE_WITH_SPACE",
  FSTRING: "FSTRING",
  DOLLAR_BRACKETS: "DOLLAR_BRACKETS",
  JINJA: "JINJA",
} as const;

export type PromptInterpolationType =
  (typeof PromptInterpolationType)[keyof typeof PromptInterpolationType];

export const ModelProvider = {
  OPEN_AI: "OPEN_AI",
  CUSTOM: "CUSTOM",
  CONFIDENT_AI: "CONFIDENT_AI",
  BEDROCK: "BEDROCK",
  ANTHROPIC: "ANTHROPIC",
  GEMINI: "GEMINI",
  X_AI: "X_AI",
  DEEPSEEK: "DEEPSEEK",
  MOONSHOT_AI: "MOONSHOT_AI",
  VERTEX_AI: "VERTEX_AI",
  AZURE: "AZURE",
  MISTRAL: "MISTRAL",
  PERPLEXITY: "PERPLEXITY",
  OPEN_ROUTER: "OPEN_ROUTER",
  PORTKEY: "PORTKEY",
  LITE_LLM: "LITE_LLM",
  TRUE_FOUNDRY: "TRUE_FOUNDRY",
  HUGGING_FACE: "HUGGING_FACE",
  TYPE_SAFE: "TYPE_SAFE",
  FAL: "FAL",
  Z_AI: "Z_AI",
  /** The same as `OPEN_ROUTER`, by the name the Python SDK has for it. */
  OPENROUTER: "OPEN_ROUTER",
} as const;

export type ModelProvider = (typeof ModelProvider)[keyof typeof ModelProvider];

export const ReasoningEffort = {
  MINIMAL: "MINIMAL",
  LOW: "LOW",
  MEDIUM: "MEDIUM",
  HIGH: "HIGH",
} as const;

export type ReasoningEffort =
  (typeof ReasoningEffort)[keyof typeof ReasoningEffort];

export const Verbosity = {
  LOW: "LOW",
  MEDIUM: "MEDIUM",
  HIGH: "HIGH",
} as const;

export type Verbosity = (typeof Verbosity)[keyof typeof Verbosity];

/** Refused before it's sent, as Confident AI doesn't say what it accepts. */
const oneOf = (values: Record<string, string>) => {
  const allowed = Object.values(values);
  return z.string().refine((value) => allowed.includes(value), {
    message: `Use one of ${allowed.join(", ")}.`,
  });
};

export const OutputSchemaFieldSchema = z.object({
  id: z.string(),
  name: z.string(),
  type: SchemaDataTypeEnum,
  description: z.string().optional().nullable(),
  required: z.boolean(),
  parentId: z.string().optional().nullable(),
});

export type OutputSchemaField = z.infer<typeof OutputSchemaFieldSchema>;

export const OutputSchemaSchema = z.object({
  id: z.string().optional().nullable(),
  name: z.string().optional().nullable(),
  fields: z.array(OutputSchemaFieldSchema).optional().nullable(),
});

export type OutputSchema = z.infer<typeof OutputSchemaSchema>;

export type StructuredSchemaField = OutputSchemaField;

export const ModelSettingsSchema = z.object({
  provider: z.string().optional(),
  name: z.string().optional(),
  temperature: z.number().optional(),
  maxTokens: z.number().optional(),
  topP: z.number().optional(),
  topK: z.number().optional(),
  frequencyPenalty: z.number().optional(),
  presencePenalty: z.number().optional(),
  stopSequence: z.array(z.string()).optional(),
  reasoningEffort: z.string().optional(),
  verbosity: z.string().optional(),
});

export type ModelSettings = z.infer<typeof ModelSettingsSchema>;

const PushedModelSettingsSchema = ModelSettingsSchema.extend({
  // Not checked against `ModelProvider`, as Confident AI can have newer ones.
  provider: z
    .string()
    .transform((name) =>
      name === "OPENROUTER" ? ModelProvider.OPENROUTER : name,
    )
    .optional(),
  reasoningEffort: oneOf(ReasoningEffort).optional(),
  verbosity: oneOf(Verbosity).optional(),
});

/** A tool call an assistant message makes, in the OpenAI chat format. */
export interface PromptToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

const ToolArgumentsSchema = z
  .union([z.string(), z.record(z.string(), z.unknown())])
  .default("{}")
  .transform((value) =>
    typeof value === "string" ? value : JSON.stringify(value),
  );

/** Takes the OpenAI format, or just the `id`, `name` and `arguments`. */
export const PromptToolCallSchema = z
  .union([
    z.object({
      id: z.string(),
      type: z.literal("function").optional(),
      function: z.object({ name: z.string(), arguments: ToolArgumentsSchema }),
    }),
    z.object({
      id: z.string(),
      name: z.string(),
      arguments: ToolArgumentsSchema,
    }),
  ])
  .transform((call): PromptToolCall => {
    const { name, arguments: args } = "function" in call ? call.function : call;
    return {
      id: call.id,
      type: "function",
      function: { name, arguments: args },
    };
  });

export type PromptToolCallInput = z.input<typeof PromptToolCallSchema>;

/** `tool_calls` and `tool_call_id` keep the names model providers take. */
export interface PromptMessageType {
  role: string;
  content: string;
  tool_calls?: PromptToolCall[];
  /** On a `tool` message, the tool call it answers. */
  tool_call_id?: string;
}

export const PromptMessageSchema = z
  .object({
    role: z.string(),
    content: z.string(),
    tool_calls: z.array(PromptToolCallSchema).nullish(),
    tool_call_id: z.string().nullish(),
  })
  .transform(
    ({ role, content, tool_calls, tool_call_id }): PromptMessageType => ({
      role,
      content,
      ...(tool_calls?.length ? { tool_calls } : {}),
      ...(tool_call_id ? { tool_call_id } : {}),
    }),
  );

export type PromptMessageInput = z.input<typeof PromptMessageSchema>;

export const SchemaDefinitionSchema = z.object({
  name: z.string(),
  fields: z.record(z.any(), z.any()),
});

export type SchemaDefinition = z.infer<typeof SchemaDefinitionSchema>;

export const ToolDataSchema = z.object({
  id: z
    .string()
    .optional()
    .default(() => randomUUID()),
  name: z.string(),
  description: z.string().optional().nullable(),
  mode: ToolModeEnum,
  /** The version to use, such as `00.00.02`. Defaults to the tool's latest. */
  version: z.string().optional().nullable(),
  structuredSchema: z.union([OutputSchemaSchema, SchemaDefinitionSchema]),
});

export type ToolData = z.input<typeof ToolDataSchema>;

export const NormalizedToolDataSchema = z.object({
  id: z.string(),
  name: z.string(),
  description: z.string(),
  mode: ToolModeEnum,
  version: z.string().optional().nullable(),
  structuredSchema: OutputSchemaSchema,
});

export type NormalizedToolData = z.infer<typeof NormalizedToolDataSchema>;

export const PullOptionsSchema = z
  .object({
    version: z.string().optional(),
    label: z.string().optional(),
    hash: z.string().optional(),
    branch: z.string().optional(),
    projectId: z.string().optional(),
    /** Seconds between background fetches. `0` stops them. Defaults to 60. */
    refresh: z.number().min(0).optional(),
    /** Use the saved copy when there is one. Defaults to true. */
    defaultToCache: z.boolean().optional(),
    /**
     * Use the saved copy when Confident AI can't be reached. Defaults to true.
     */
    fallbackToCache: z.boolean().optional(),
    /**
     * Save a copy. Defaults to true. Only read with `refresh: 0`, as
     * refreshing keeps a saved copy up to date.
     */
    writeToCache: z.boolean().optional(),
  })
  .optional();

export type PullOptions = z.infer<typeof PullOptionsSchema>;

export const CreateVersionOptionsSchema = z
  .object({
    /** The commit to release. */
    hash: z.string().optional(),
    /** @deprecated Use `hash` instead. */
    commit: z.string().optional(),
    projectId: z.string().optional(),
  })
  .optional();

export type CreateVersionOptions = z.infer<typeof CreateVersionOptionsSchema>;

const PromptVersionSchema = z.object({
  id: z.string(),
  version: z.string(),
});

export const GetVersionsResponseSchema = z.object({
  data: z.object({
    textVersions: z.array(PromptVersionSchema).optional(),
    messagesVersions: z.array(PromptVersionSchema).optional(),
  }),
});

const PromptCommitSchema = z.object({
  id: z.string(),
  hash: z.string(),
  message: z.string(),
});

export const GetCommitsResponseSchema = z.object({
  data: z.object({
    commits: z.array(PromptCommitSchema),
  }),
});

export const CreateVersionResponseSchema = z.object({
  data: z.object({
    version: z.string(),
    hash: z.string(),
  }),
});

export const PushOptionsSchema = z
  .object({
    text: z.string().optional(),
    messages: z.array(PromptMessageSchema).optional(),
    interpolationType: oneOf(PromptInterpolationType).optional(),
    version: z.string().optional(),
    label: z.string().optional(),
    modelSettings: PushedModelSettingsSchema.optional(),
    outputType: OutputTypeEnum.optional(),
    outputSchema: z
      .union([OutputSchemaSchema, SchemaDefinitionSchema])
      .optional(),
    tools: z.array(ToolDataSchema).optional(),
    branch: z.string().optional(),
    /** What changed in this commit. */
    commitMessage: z.string().optional(),
    projectId: z.string().optional(),
  })
  .optional();

export type PushOptions = z.input<typeof PushOptionsSchema>;

export const PromptResponseSchema = z.object({
  data: z.object({
    id: z.string().optional(),
    /** Only a push returns it. */
    promptId: z.string().optional(),
    hash: z.string().optional(),
    version: z.string().optional().nullable(),
    label: z.string().optional().nullable(),
    text: z.string().optional().nullable(),
    messages: z.array(PromptMessageSchema).optional().nullable(),
    type: z.string().optional(),
    interpolationType: z.string().optional(),
    promptVersionId: z.string().optional(),
    modelSettings: ModelSettingsSchema.optional().nullable(),
    outputType: OutputTypeEnum.optional().nullable(),
    outputSchema: OutputSchemaSchema.optional().nullable(),
    tools: z.array(NormalizedToolDataSchema).optional().nullable(),
  }),
  link: z.string().optional().nullable(),
});

export type PromptResponse = z.infer<typeof PromptResponseSchema>;

export const PromptBranchSchema = z.object({
  id: z.string(),
  name: z.string(),
});

export type PromptBranch = z.infer<typeof PromptBranchSchema>;

export const GetBranchesResponseSchema = z.object({
  data: z.object({
    branches: z.array(PromptBranchSchema),
  }),
});
