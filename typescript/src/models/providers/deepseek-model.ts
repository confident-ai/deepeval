import { readSetting } from "@/config/settings";
import {
  DeepEvalOpenAICompatibleModel,
  type OpenAICompatibleModelOptions,
} from "@/models/openai-compatible-model";
import type { ModelNamespace } from "@/models/registry";

export type DeepSeekModelOptions = OpenAICompatibleModelOptions;

const DEFAULT_DEEPSEEK_MODEL = "deepseek-chat";
const DEEPSEEK_BASE_URL = "https://api.deepseek.com";

/**
 * DeepSeek evaluation model, via the OpenAI SDK pointed at DeepSeek's
 * OpenAI-compatible endpoint.
 */
export class DeepSeekModel extends DeepEvalOpenAICompatibleModel {
  protected providerLabel = "DeepSeek";
  protected apiKeyEnvVar = "DEEPSEEK_API_KEY";
  protected registryNamespace: ModelNamespace = "deepseek";

  constructor(options: DeepSeekModelOptions = {}) {
    super({
      ...options,
      model:
        options.model ??
        readSetting("DEEPSEEK_MODEL_NAME") ??
        DEFAULT_DEEPSEEK_MODEL,
      apiKey: options.apiKey ?? readSetting("DEEPSEEK_API_KEY"),
      baseURL: options.baseURL ?? DEEPSEEK_BASE_URL,
    });
  }
}
