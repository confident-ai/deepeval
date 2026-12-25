import type { ZodType } from "zod";
import {
  DeepEvalBaseLLM,
  type ExtraGenerationParams,
  type GenerationResult,
} from "@/models/base-model";
import { parseBool, parseNumber } from "@/config/utils";
import { extractJson, importOptional, requireApiKey } from "@/models/utils";
import { anthropicContent } from "@/models/multimodal";
import { defaultModelName, type ModelNamespace } from "@/models/registry";

const DEFAULT_MAX_TOKENS = 4096;
// Anthropic's `max_tokens` caps thinking plus response text, and its minimum
// thinking budget is 1024, so a thinking request needs headroom for both.
const DEFAULT_THINKING_MAX_TOKENS = 8192;
const MIN_THINKING_BUDGET_TOKENS = 1024;
// From Claude Opus 4.7 on, `thinking.type: "enabled"` with a manual budget is
// rejected; thinking is switched on with `{ type: "adaptive" }` instead.
const ADAPTIVE_THINKING_PREFIXES = [
  "claude-opus-4-7",
  "claude-opus-4-8",
  "claude-opus-5",
  "claude-sonnet-5",
];
// `@anthropic-ai/sdk` 1.0 moved to API version 2026-10-21, which rejects these
// with a 400 even at their default values.
const SAMPLING_PARAMS = ["temperature", "top_p", "top_k"];

/** Any other key is forwarded to `messages.create(...)`. */
export interface AnthropicModelOptions extends ExtraGenerationParams {
  model?: string;
  apiKey?: string;
  /**
   * Defaults to `0`. Pass `null` to omit it from the request entirely. Never
   * sent with `@anthropic-ai/sdk` 1.0 and later, whose API version rejects it.
   */
  temperature?: number | null;
  maxTokens?: number;
  costPerInputToken?: number;
  costPerOutputToken?: number;
}

export class AnthropicModel extends DeepEvalBaseLLM {
  private readonly apiKey: string;
  private readonly maxTokens?: number;
  private readonly extraParams: ExtraGenerationParams;
  private client?: any;
  protected registryNamespace: ModelNamespace = "anthropic";
  private sdkRejectsSampling = false;
  private warnedSamplingDropped = false;

  constructor(options: AnthropicModelOptions = {}) {
    const {
      model,
      apiKey,
      temperature,
      maxTokens,
      costPerInputToken,
      costPerOutputToken,
      ...extraParams
    } = options;

    super(
      model ??
        process.env.ANTHROPIC_MODEL_NAME ??
        defaultModelName("anthropic"),
    );
    this.apiKey = apiKey ?? process.env.ANTHROPIC_API_KEY ?? "";
    this.temperature = temperature;
    this.maxTokens = maxTokens;
    this.costPerInputToken = costPerInputToken;
    this.costPerOutputToken = costPerOutputToken;
    this.extraParams = extraParams;
  }

  private async getClient(): Promise<any> {
    if (!this.client) {
      const { default: Anthropic } = await importOptional(
        "@anthropic-ai/sdk",
        "Anthropic",
      );
      const { VERSION } = await importOptional(
        "@anthropic-ai/sdk/version",
        "Anthropic",
      );
      this.sdkRejectsSampling = Number.parseInt(VERSION, 10) >= 1;
      this.client = new Anthropic({
        apiKey: requireApiKey(this.apiKey, "Anthropic", "ANTHROPIC_API_KEY"),
      });
    }
    return this.client;
  }

  /**
   * Read at resolve time, not in the constructor, so `editSettings` mid-run is
   * picked up.
   */
  private thinkingEnabled(): boolean {
    return (
      (parseBool(process.env.DEEPEVAL_MODEL_THINKING) ?? false) &&
      this.modelData.supportsThinking === true
    );
  }

  /**
   * The budget and the `thinking` block, sized together because `max_tokens`
   * caps thinking and response text as one. `thinking` is left out where it is
   * not ours to set: models that always think reject a disabled block, and
   * older ones reject the parameter outright.
   */
  protected resolveThinking(): {
    maxTokens: number;
    thinking?: Record<string, unknown>;
  } {
    const enabled = this.thinkingEnabled();
    const maxTokens =
      this.maxTokens ??
      (enabled ? DEFAULT_THINKING_MAX_TOKENS : DEFAULT_MAX_TOKENS);

    if (this.modelData.supportsThinking !== true) return { maxTokens };
    if (!enabled) return { maxTokens, thinking: { type: "disabled" } };
    if (
      ADAPTIVE_THINKING_PREFIXES.some((prefix) =>
        (this.modelName ?? "").startsWith(prefix),
      )
    ) {
      return { maxTokens, thinking: { type: "adaptive" } };
    }

    const budgetTokens = Math.max(
      MIN_THINKING_BUDGET_TOKENS,
      Math.floor(maxTokens / 2),
    );
    if (maxTokens <= budgetTokens) {
      throw new Error(
        `Thinking needs at least ${MIN_THINKING_BUDGET_TOKENS} tokens of ` +
          `budget on top of the response itself, but maxTokens is ` +
          `${maxTokens} and caps thinking and response together. Raise ` +
          `maxTokens above ${MIN_THINKING_BUDGET_TOKENS * 2} or unset ` +
          `DEEPEVAL_MODEL_THINKING.`,
      );
    }
    return {
      maxTokens,
      thinking: { type: "enabled", budget_tokens: budgetTokens },
    };
  }

  async generate<T = string>(
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    const client = await this.getClient();

    const { maxTokens, thinking } = this.resolveThinking();
    // A thinking request only accepts the default temperature.
    const temperature =
      thinking?.type === "enabled" || thinking?.type === "adaptive"
        ? undefined
        : this.resolveTemperature();
    const params: Record<string, unknown> = {
      ...(temperature !== undefined && { temperature }),
      ...this.extraParams,
    };
    if (this.sdkRejectsSampling) this.dropSamplingParams(params);
    const message = await client.messages.create({
      model: this.modelName,
      max_tokens: maxTokens,
      ...(thinking !== undefined && { thinking }),
      messages: [{ role: "user", content: anthropicContent(prompt) }],
      ...params,
    });

    const text: string = (message.content ?? [])
      .filter((block: any) => block.type === "text")
      .map((block: any) => block.text)
      .join("");
    const cost = this.resolveCost(
      message.usage?.input_tokens,
      message.usage?.output_tokens,
    );

    if (schema) {
      return { output: schema.parse(extractJson(text)), cost };
    }
    return { output: text as T, cost };
  }

  /** Warns once when the caller configured a parameter, not for defaults. */
  private dropSamplingParams(params: Record<string, unknown>): void {
    const temperatureConfigured =
      this.temperature != null ||
      parseNumber(process.env.TEMPERATURE) !== undefined;
    const configured = SAMPLING_PARAMS.filter(
      (key) =>
        params[key] !== undefined &&
        (key !== "temperature" || temperatureConfigured),
    );
    for (const key of SAMPLING_PARAMS) delete params[key];
    if (configured.length > 0 && !this.warnedSamplingDropped) {
      this.warnedSamplingDropped = true;
      console.warn(
        `Not sending ${configured.join(", ")} to Anthropic: the API version ` +
          `used by @anthropic-ai/sdk 1.0 and later rejects sampling ` +
          `parameters, so the API defaults apply.`,
      );
    }
  }

  getModelName(): string {
    return this.modelName ?? defaultModelName("anthropic");
  }

  supportsMultimodal(): boolean {
    return this.modelData.supportsMultimodal ?? true;
  }
}
