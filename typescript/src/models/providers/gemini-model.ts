import type { ZodType } from "zod";
import { parseBool, parseNumber } from "@/config/utils";
import {
  DeepEvalBaseLLM,
  type ExtraGenerationParams,
  type GenerationResult,
} from "@/models/base-model";
import {
  extractJson,
  importOptional,
  requireApiKey,
  toJsonSchema,
} from "@/models/utils";
import { geminiContents, geminiInteractionsInput } from "@/models/multimodal";
import { defaultModelName, type ModelNamespace } from "@/models/registry";

const INTERACTIONS_TOP_LEVEL_KEYS = new Set([
  "system_instruction",
  "generation_config",
  "safety_settings",
  "response_format",
  "store",
  "background",
  "previous_interaction_id",
  "service_tier",
  "tools",
  "response_modalities",
  "stream",
  "agent",
  "agent_config",
  "api_version",
]);

function extractInteractionText(interaction: any): string {
  if (typeof interaction?.output_text === "string") {
    return interaction.output_text;
  }
  if (Array.isArray(interaction?.outputs)) {
    const texts = interaction.outputs
      .filter(
        (item: any) => item?.type === "text" && typeof item?.text === "string",
      )
      .map((item: any) => item.text);
    if (texts.length > 0) return texts.join("");
  }
  return "";
}

/**
 * Any other key is merged into the `generateContent` request `config` (or into
 * the Interactions API request / `generation_config` when `useInteractionsApi`
 * is `true`).
 */
export interface GeminiModelOptions extends ExtraGenerationParams {
  model?: string;
  apiKey?: string;
  /** Defaults to `0`. Pass `null` to omit it from the request entirely. */
  temperature?: number | null;
  useVertexAI?: boolean;
  /** Opt in to the Gemini Interactions API (`client.interactions.create()`). */
  useInteractionsApi?: boolean;
  project?: string;
  location?: string;
  costPerInputToken?: number;
  costPerOutputToken?: number;
}

export class GeminiModel extends DeepEvalBaseLLM {
  private readonly apiKey: string;
  private readonly useVertexAI: boolean;
  private readonly useInteractionsApi: boolean;
  private readonly project?: string;
  private readonly location?: string;
  private readonly extraParams: ExtraGenerationParams;
  private client?: any;
  protected registryNamespace: ModelNamespace = "gemini";

  constructor(options: GeminiModelOptions = {}) {
    const {
      model,
      apiKey,
      temperature,
      useVertexAI: useVertexAIOption,
      useInteractionsApi = false,
      project,
      location,
      costPerInputToken,
      costPerOutputToken,
      ...extraParams
    } = options;

    const useVertexAI =
      useVertexAIOption ??
      parseBool(process.env.GOOGLE_GENAI_USE_VERTEXAI) ??
      false;

    super(
      model ??
        // Vertex AI deployments name models differently from the Gemini API.
        (useVertexAI ? process.env.VERTEX_AI_MODEL_NAME : undefined) ??
        process.env.GEMINI_MODEL_NAME ??
        defaultModelName("gemini"),
    );
    this.apiKey =
      apiKey ?? process.env.GOOGLE_API_KEY ?? process.env.GEMINI_API_KEY ?? "";
    this.temperature = temperature;
    this.useVertexAI = useVertexAI;
    this.useInteractionsApi = useInteractionsApi;
    this.project = project ?? process.env.GOOGLE_CLOUD_PROJECT;
    this.location = location ?? process.env.GOOGLE_CLOUD_LOCATION;
    this.costPerInputToken = costPerInputToken;
    this.costPerOutputToken = costPerOutputToken;
    this.extraParams = extraParams;
  }

  private async getClient(): Promise<any> {
    if (!this.client) {
      const { GoogleGenAI } = await importOptional("@google/genai", "Gemini");
      this.client = this.useVertexAI
        ? new GoogleGenAI({
            vertexai: true,
            project: this.project,
            location: this.location,
          })
        : new GoogleGenAI({
            apiKey: requireApiKey(this.apiKey, "Gemini", "GOOGLE_API_KEY"),
          });
    }
    return this.client;
  }

  /**
   * Google warns that temperatures below the default 1.0 make Gemini 3 models
   * loop or reason worse, so they get the default unless a temperature was
   * explicitly configured, which is always sent.
   */
  private resolveGeminiTemperature(): number | undefined {
    if (this.temperature === null) return undefined;
    if (this.modelData.supportsTemperature === false) {
      return this.temperature ?? parseNumber(process.env.TEMPERATURE);
    }
    return this.resolveTemperature();
  }

  private async generateWithInteractions<T>(
    client: any,
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    const create = client.interactions?.create;
    if (typeof create !== "function") {
      throw new Error(
        "GeminiModel with useInteractionsApi: true requires a @google/genai SDK version that supports client.interactions.create(). Upgrade with: npm install @google/genai@latest (v3.x recommended) or set useInteractionsApi: false to use generateContent.",
      );
    }

    const temperature = this.resolveGeminiTemperature();
    const request: Record<string, unknown> = {
      model: this.modelName,
      input: await geminiInteractionsInput(prompt),
    };
    const generationConfig: Record<string, unknown> = {
      ...(temperature !== undefined && { temperature }),
    };
    let explicitGenerationConfig: Record<string, unknown> | undefined;

    for (const [key, value] of Object.entries(this.extraParams)) {
      if (
        key === "generation_config" &&
        value !== null &&
        typeof value === "object" &&
        !Array.isArray(value)
      ) {
        explicitGenerationConfig = { ...(value as Record<string, unknown>) };
      } else if (INTERACTIONS_TOP_LEVEL_KEYS.has(key)) {
        request[key] = value;
      } else {
        generationConfig[key] = value;
      }
    }

    if (explicitGenerationConfig) {
      Object.assign(generationConfig, explicitGenerationConfig);
    }
    if (Object.keys(generationConfig).length > 0) {
      request.generation_config = generationConfig;
    }
    if (schema && request.response_format === undefined) {
      request.response_format = {
        type: "text",
        mime_type: "application/json",
        schema: toJsonSchema(schema),
      };
    }
    if (request.store === undefined) {
      request.store = Boolean(
        request.background || request.previous_interaction_id,
      );
    }

    const interaction = await create.call(client.interactions, request);
    const text = extractInteractionText(interaction);
    const usage = interaction?.usage;
    const inputTokens = usage?.total_input_tokens ?? usage?.totalInputTokens;
    const baseOutputTokens =
      usage?.total_output_tokens ?? usage?.totalOutputTokens;
    const thoughtTokens =
      usage?.total_thought_tokens ?? usage?.totalThoughtTokens;
    const outputTokens =
      typeof thoughtTokens === "number" && thoughtTokens > 0
        ? (baseOutputTokens ?? 0) + thoughtTokens
        : baseOutputTokens;
    const cost = this.resolveCost(inputTokens, outputTokens);

    if (schema) {
      return { output: schema.parse(extractJson(text)), cost };
    }
    return { output: text as T, cost };
  }

  async generate<T = string>(
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    const client = await this.getClient();

    if (this.useInteractionsApi) {
      return this.generateWithInteractions(client, prompt, schema);
    }

    const temperature = this.resolveGeminiTemperature();
    const config: Record<string, unknown> = {
      ...(temperature !== undefined && { temperature }),
    };
    if (schema) {
      config.responseMimeType = "application/json";
    }
    Object.assign(config, this.extraParams);

    const response = await client.models.generateContent({
      model: this.modelName,
      contents: await geminiContents(prompt),
      config,
    });

    const text: string = response.text ?? "";
    const cost = this.resolveCost(
      response.usageMetadata?.promptTokenCount,
      response.usageMetadata?.candidatesTokenCount,
    );

    if (schema) {
      return { output: schema.parse(extractJson(text)), cost };
    }
    return { output: text as T, cost };
  }

  getModelName(): string {
    return this.modelName ?? defaultModelName("gemini");
  }

  supportsMultimodal(): boolean {
    return this.modelData.supportsMultimodal ?? true;
  }
}
