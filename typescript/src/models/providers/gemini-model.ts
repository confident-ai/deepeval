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
import { geminiContents, geminiInteractionInput } from "@/models/multimodal";
import { defaultModelName, type ModelNamespace } from "@/models/registry";

/** Any other key is forwarded to the active Gemini generation API. */
export interface GeminiModelOptions extends ExtraGenerationParams {
  model?: string;
  apiKey?: string;
  /** Defaults to `0`. Pass `null` to omit it from the request entirely. */
  temperature?: number | null;
  useVertexAI?: boolean;
  project?: string;
  location?: string;
  costPerInputToken?: number;
  costPerOutputToken?: number;
  /** Use the opt-in Gemini Interactions API instead of GenerateContent. */
  useInteractionsApi?: boolean;
}

export class GeminiModel extends DeepEvalBaseLLM {
  private readonly apiKey: string;
  private readonly useVertexAI: boolean;
  private readonly project?: string;
  private readonly location?: string;
  private readonly extraParams: ExtraGenerationParams;
  private readonly useInteractionsApi: boolean;
  private client?: any;
  protected registryNamespace: ModelNamespace = "gemini";

  constructor(options: GeminiModelOptions = {}) {
    const {
      model,
      apiKey,
      temperature,
      useVertexAI: useVertexAIOption,
      project,
      location,
      costPerInputToken,
      costPerOutputToken,
      useInteractionsApi = false,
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
    this.project = project ?? process.env.GOOGLE_CLOUD_PROJECT;
    this.location = location ?? process.env.GOOGLE_CLOUD_LOCATION;
    this.costPerInputToken = costPerInputToken;
    this.costPerOutputToken = costPerOutputToken;
    this.extraParams = extraParams;
    this.useInteractionsApi = useInteractionsApi;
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

  async generate<T = string>(
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    const client = await this.getClient();

    if (this.useInteractionsApi) {
      return this.generateWithInteractions<T>(client, prompt, schema);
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

  private async generateWithInteractions<T>(
    client: any,
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    if (typeof client.interactions?.create !== "function") {
      throw new Error(
        "Gemini Interactions API is unavailable in the installed @google/genai SDK. Upgrade to a version that supports interactions.create().",
      );
    }

    const temperature = this.resolveGeminiTemperature();
    const {
      background,
      previous_interaction_id,
      store,
      generation_config,
      ...extraParams
    } = this.extraParams;

    if (
      store === false &&
      (background === true || previous_interaction_id !== undefined)
    ) {
      throw new Error(
        "Gemini Interactions requires store=true when background mode or previous_interaction_id is used.",
      );
    }

    const request: Record<string, unknown> = {
      ...extraParams,
      model: this.modelName,
      input: await geminiInteractionInput(prompt),
      store: store ?? Boolean(background || previous_interaction_id),
      ...(background !== undefined && { background }),
      ...(previous_interaction_id !== undefined && { previous_interaction_id }),
      ...((generation_config || temperature !== undefined) && {
        generation_config: {
          ...(generation_config as Record<string, unknown> | undefined),
          ...(temperature !== undefined && { temperature }),
        },
      }),
      ...(schema && { response_format: toJsonSchema(schema) }),
    };

    const interaction = await client.interactions.create(request);
    const text: string = interaction.output_text ?? "";
    const usage = interaction.usage ?? {};
    const outputTokens =
      usage.total_output_tokens == null && usage.total_thought_tokens == null
        ? undefined
        : (usage.total_output_tokens ?? 0) + (usage.total_thought_tokens ?? 0);
    const cost = this.resolveCost(usage.total_input_tokens, outputTokens);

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
