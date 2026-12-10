import {
  DeepEvalOpenAICompatibleModel,
  type OpenAICompatibleModelOptions,
} from "@/models/openai-compatible-model";

export type VercelAIGatewayModelOptions = OpenAICompatibleModelOptions;

const VERCEL_AI_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1";
const DEFAULT_VERCEL_AI_GATEWAY_MODEL = "openai/gpt-4.1";

/**
 * Vercel AI Gateway (https://vercel.com/docs/ai-gateway), via the OpenAI SDK.
 * Access 100+ models across providers with zero markup and unified spend tracking.
 */
export class VercelAIGatewayModel extends DeepEvalOpenAICompatibleModel {
  protected providerLabel = "Vercel AI Gateway";
  protected apiKeyEnvVar = "AI_GATEWAY_API_KEY";
  protected costEnvPrefix = "VERCEL_AI_GATEWAY";

  constructor(options: VercelAIGatewayModelOptions = {}) {
    super({
      ...options,
      model:
        options.model ??
        process.env.VERCEL_AI_GATEWAY_MODEL_NAME ??
        DEFAULT_VERCEL_AI_GATEWAY_MODEL,
      apiKey:
        options.apiKey ??
        process.env.AI_GATEWAY_API_KEY ??
        process.env.VERCEL_AI_GATEWAY_API_KEY,
      baseURL:
        options.baseURL ??
        process.env.VERCEL_AI_GATEWAY_BASE_URL ??
        VERCEL_AI_GATEWAY_BASE_URL,
    });
  }
}
