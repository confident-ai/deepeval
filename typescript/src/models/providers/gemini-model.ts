import { readSetting } from "@/config/settings";
import type { ZodType } from "zod";
import { parseBool, parseNumber } from "@/config/utils";
import {
  DeepEvalBaseLLM,
  type ExtraGenerationParams,
  type GenerationResult,
} from "@/models/base-model";
import { extractJson, importOptional, requireApiKey } from "@/models/utils";
import { geminiContents } from "@/models/multimodal";
import { defaultModelName, type ModelNamespace } from "@/models/registry";

/** Any other key is merged into the `generateContent` request `config`. */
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
}

export class GeminiModel extends DeepEvalBaseLLM {
  private readonly apiKey: string;
  private readonly useVertexAI: boolean;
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
      project,
      location,
      costPerInputToken,
      costPerOutputToken,
      ...extraParams
    } = options;

    const useVertexAI =
      useVertexAIOption ??
      parseBool(readSetting("GOOGLE_GENAI_USE_VERTEXAI")) ??
      false;

    super(
      model ??
        // Vertex AI deployments name models differently from the Gemini API.
        (useVertexAI ? readSetting("VERTEX_AI_MODEL_NAME") : undefined) ??
        readSetting("GEMINI_MODEL_NAME") ??
        defaultModelName("gemini"),
    );
    this.apiKey =
      apiKey ??
      readSetting("GOOGLE_API_KEY") ??
      readSetting("GEMINI_API_KEY") ??
      "";
    this.temperature = temperature;
    this.useVertexAI = useVertexAI;
    this.project = project ?? readSetting("GOOGLE_CLOUD_PROJECT");
    this.location = location ?? readSetting("GOOGLE_CLOUD_LOCATION");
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
      return this.temperature ?? parseNumber(readSetting("TEMPERATURE"));
    }
    return this.resolveTemperature();
  }

  async generate<T = string>(
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    const client = await this.getClient();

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
    const { promptTokenCount, candidatesTokenCount, thoughtsTokenCount } =
      response.usageMetadata ?? {};
    // Thinking is billed as output, but isn't in the candidates' count.
    const outputTokens =
      candidatesTokenCount == null && thoughtsTokenCount == null
        ? undefined
        : (candidatesTokenCount ?? 0) + (thoughtsTokenCount ?? 0);
    const usage = this.resolveUsage(promptTokenCount, outputTokens);

    if (schema) {
      return { output: schema.parse(extractJson(text)), ...usage };
    }
    return { output: text as T, ...usage };
  }

  getModelName(): string {
    return this.modelName ?? defaultModelName("gemini");
  }

  supportsMultimodal(): boolean {
    return this.modelData.supportsMultimodal ?? true;
  }
}
