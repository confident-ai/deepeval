import { DeepEvalError } from "@/errors";
import { requireApiKey } from "@/models/utils";

/** Turns text into vectors, to compare what texts mean. */
export abstract class DeepEvalBaseEmbeddingModel {
  /** One vector for each text, in the same order. */
  abstract embedTexts(texts: string[]): Promise<number[][]>;

  async embedText(text: string): Promise<number[]> {
    const [embedding] = await this.embedTexts([text]);
    return embedding;
  }

  abstract getModelName(): string;
}

const DEFAULT_MODEL = "text-embedding-3-small";
const OPENAI_MODELS = [
  DEFAULT_MODEL,
  "text-embedding-3-large",
  "text-embedding-ada-002",
];

export interface OpenAIEmbeddingModelOptions {
  /** Defaults to `text-embedding-3-small`. */
  model?: string;
  /** Defaults to `OPENAI_API_KEY`. */
  apiKey?: string;
  /** Of another server with OpenAI's API, which can have any model. */
  baseURL?: string;
}

export class OpenAIEmbeddingModel extends DeepEvalBaseEmbeddingModel {
  private readonly model: string;
  private readonly apiKey: string;
  private readonly baseURL?: string;

  constructor(options: OpenAIEmbeddingModelOptions = {}) {
    super();
    this.model = options.model ?? DEFAULT_MODEL;
    this.baseURL = options.baseURL;
    if (!this.baseURL && !OPENAI_MODELS.includes(this.model))
      throw new DeepEvalError(
        `Invalid model. Available OpenAI Embedding models: ${OPENAI_MODELS.join(", ")}`,
      );
    this.apiKey = requireApiKey(
      options.apiKey ?? process.env.OPENAI_API_KEY,
      "OpenAI",
      "OPENAI_API_KEY",
    );
  }

  async embedTexts(texts: string[]): Promise<number[][]> {
    const { default: OpenAI } = await import("openai");
    const client = new OpenAI({ apiKey: this.apiKey, baseURL: this.baseURL });
    const { data } = await client.embeddings.create({
      model: this.model,
      input: texts,
    });
    return data.map(({ embedding }) => embedding);
  }

  getModelName(): string {
    return `${this.model} (OpenAI)`;
  }
}

export function initializeEmbeddingModel(
  model?: DeepEvalBaseEmbeddingModel | string,
): DeepEvalBaseEmbeddingModel {
  if (model instanceof DeepEvalBaseEmbeddingModel) return model;
  return new OpenAIEmbeddingModel({ model });
}
