import { getSettings, readSetting } from "@/config/settings";
import { DeepEvalError } from "@/errors";
import { importOptional, requireApiKey } from "@/models/utils";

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

const dot = (a: number[], b: number[]) =>
  a.reduce((sum, value, i) => sum + value * b[i], 0);

/** From -1 to 1, or 0 when a vector has no direction. */
export const cosineSimilarity = (a: number[], b: number[]): number =>
  dot(a, b) / ((Math.sqrt(dot(a, a)) || 1) * (Math.sqrt(dot(b, b)) || 1));

const DEFAULT_MODEL = "text-embedding-3-small";
const OPENAI_MODELS = [
  DEFAULT_MODEL,
  "text-embedding-3-large",
  "text-embedding-ada-002",
];
const DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434";

/** The placeholder key `set-ollama-embeddings` writes, as in Python. */
const OLLAMA_API_KEY = "ollama";

const required = (
  value: string | undefined,
  provider: string,
  option: string,
  envVar: string,
): string => {
  if (value) return value;
  throw new DeepEvalError(
    `${provider} embeddings need \`${option}\`. Pass it or set ${envVar}.`,
  );
};

interface EmbeddingExtras {
  /** More parameters for every request, such as OpenAI's `dimensions`. */
  extraParams?: Record<string, unknown>;
  /** More options for the client, such as OpenAI's `timeout`. */
  clientOptions?: Record<string, unknown>;
}

async function embedWithOpenAI(
  client: any,
  model: string,
  texts: string[],
  extraParams?: Record<string, unknown>,
): Promise<number[][]> {
  const { data } = await client.embeddings.create({
    model,
    input: texts,
    // The client asks for base64 by default, and reads the numbers of a server
    // that ignores it as zeros.
    encoding_format: "float",
    ...extraParams,
  });
  return data.map(({ embedding }: { embedding: number[] }) => embedding);
}

export interface OpenAIEmbeddingModelOptions extends EmbeddingExtras {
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

  constructor(private readonly options: OpenAIEmbeddingModelOptions = {}) {
    super();
    this.model = options.model ?? DEFAULT_MODEL;
    this.baseURL = options.baseURL;
    if (!this.baseURL && !OPENAI_MODELS.includes(this.model))
      throw new DeepEvalError(
        `Invalid model. Available OpenAI Embedding models: ${OPENAI_MODELS.join(", ")}`,
      );
    this.apiKey = requireApiKey(
      options.apiKey ?? readSetting("OPENAI_API_KEY"),
      "OpenAI",
      "OPENAI_API_KEY",
    );
  }

  async embedTexts(texts: string[]): Promise<number[][]> {
    const { default: OpenAI } = await import("openai");
    const { extraParams, clientOptions } = this.options;
    const client = new OpenAI({
      ...clientOptions,
      apiKey: this.apiKey,
      baseURL: this.baseURL,
    });
    return embedWithOpenAI(client, this.model, texts, extraParams);
  }

  getModelName(): string {
    return `${this.model} (OpenAI)`;
  }
}

export interface AzureOpenAIEmbeddingModelOptions extends EmbeddingExtras {
  /** Defaults to `AZURE_EMBEDDING_MODEL_NAME`, then the deployment's name. */
  model?: string;
  /** Defaults to `AZURE_EMBEDDING_DEPLOYMENT_NAME`. */
  deployment?: string;
  /** Defaults to `AZURE_OPENAI_ENDPOINT`. */
  endpoint?: string;
  /** Defaults to `OPENAI_API_VERSION`. */
  apiVersion?: string;
  /** Defaults to `AZURE_OPENAI_API_KEY`. */
  apiKey?: string;
}

export class AzureOpenAIEmbeddingModel extends DeepEvalBaseEmbeddingModel {
  private readonly model: string;
  private readonly client: Record<string, string>;

  constructor(private readonly options: AzureOpenAIEmbeddingModelOptions = {}) {
    super();
    const deployment = required(
      options.deployment ?? readSetting("AZURE_EMBEDDING_DEPLOYMENT_NAME"),
      "Azure OpenAI",
      "deployment",
      "AZURE_EMBEDDING_DEPLOYMENT_NAME",
    );
    this.model =
      options.model ??
      (readSetting("AZURE_EMBEDDING_MODEL_NAME") || deployment);
    this.client = {
      deployment,
      endpoint: required(
        options.endpoint ?? readSetting("AZURE_OPENAI_ENDPOINT"),
        "Azure OpenAI",
        "endpoint",
        "AZURE_OPENAI_ENDPOINT",
      ).replace(/\/+$/, ""),
      apiVersion: required(
        options.apiVersion ?? readSetting("OPENAI_API_VERSION"),
        "Azure OpenAI",
        "apiVersion",
        "OPENAI_API_VERSION",
      ),
      apiKey: requireApiKey(
        options.apiKey ?? readSetting("AZURE_OPENAI_API_KEY"),
        "Azure OpenAI",
        "AZURE_OPENAI_API_KEY",
      ),
    };
  }

  async embedTexts(texts: string[]): Promise<number[][]> {
    const { AzureOpenAI } = await import("openai");
    const { extraParams, clientOptions } = this.options;
    const client = new AzureOpenAI({
      ...clientOptions,
      ...this.client,
      // Else `OPENAI_BASE_URL` is read, which can't go with an endpoint.
      baseURL: null,
    });
    return embedWithOpenAI(client, this.model, texts, extraParams);
  }

  getModelName(): string {
    return `${this.model} (Azure)`;
  }
}

export interface LocalEmbeddingModelOptions extends EmbeddingExtras {
  /** Defaults to `LOCAL_EMBEDDING_MODEL_NAME`. */
  model?: string;
  /** Defaults to `LOCAL_EMBEDDING_BASE_URL`. */
  baseURL?: string;
  /** Defaults to `LOCAL_EMBEDDING_API_KEY`. */
  apiKey?: string;
}

/** A server of your own with OpenAI's API, such as vLLM or LM Studio. */
export class LocalEmbeddingModel extends DeepEvalBaseEmbeddingModel {
  private readonly model: string;
  private readonly client: Record<string, string>;

  constructor(private readonly options: LocalEmbeddingModelOptions = {}) {
    super();
    this.model = required(
      options.model ?? readSetting("LOCAL_EMBEDDING_MODEL_NAME"),
      "Local",
      "model",
      "LOCAL_EMBEDDING_MODEL_NAME",
    );
    this.client = {
      baseURL: required(
        options.baseURL ?? readSetting("LOCAL_EMBEDDING_BASE_URL"),
        "Local",
        "baseURL",
        "LOCAL_EMBEDDING_BASE_URL",
      ),
      apiKey: requireApiKey(
        options.apiKey ?? readSetting("LOCAL_EMBEDDING_API_KEY"),
        "Local embedding model",
        "LOCAL_EMBEDDING_API_KEY",
      ),
    };
  }

  async embedTexts(texts: string[]): Promise<number[][]> {
    const { default: OpenAI } = await import("openai");
    const { extraParams, clientOptions } = this.options;
    const client = new OpenAI({ ...clientOptions, ...this.client });
    return embedWithOpenAI(client, this.model, texts, extraParams);
  }

  getModelName(): string {
    return `${this.model} (Local Model)`;
  }
}

export interface OllamaEmbeddingModelOptions extends EmbeddingExtras {
  /** Defaults to `LOCAL_EMBEDDING_MODEL_NAME`. */
  model?: string;
  /** Defaults to `LOCAL_EMBEDDING_BASE_URL`, then Ollama's own default. */
  baseURL?: string;
}

export class OllamaEmbeddingModel extends DeepEvalBaseEmbeddingModel {
  private readonly model: string;
  private readonly baseURL: string;

  constructor(private readonly options: OllamaEmbeddingModelOptions = {}) {
    super();
    this.model = required(
      options.model ?? readSetting("LOCAL_EMBEDDING_MODEL_NAME"),
      "Ollama",
      "model",
      "LOCAL_EMBEDDING_MODEL_NAME",
    );
    this.baseURL =
      options.baseURL ??
      (readSetting("LOCAL_EMBEDDING_BASE_URL") || DEFAULT_OLLAMA_BASE_URL);
  }

  async embedTexts(texts: string[]): Promise<number[][]> {
    const { Ollama } = await importOptional("ollama", "Ollama");
    const client = new Ollama({
      ...this.options.clientOptions,
      host: this.baseURL,
    });
    const { embeddings } = await client.embed({
      model: this.model,
      input: texts,
      ...this.options.extraParams,
    });
    return embeddings;
  }

  getModelName(): string {
    return `${this.model} (Ollama)`;
  }
}

/**
 * The model given, or the one the `set-*-embeddings` commands chose. As in
 * Python, that choice comes before the name of an OpenAI model.
 */
export function initializeEmbeddingModel(
  model?: DeepEvalBaseEmbeddingModel | string,
): DeepEvalBaseEmbeddingModel {
  if (model instanceof DeepEvalBaseEmbeddingModel) return model;
  const settings = getSettings();
  if (settings.USE_LOCAL_EMBEDDINGS)
    return settings.LOCAL_EMBEDDING_API_KEY === OLLAMA_API_KEY
      ? new OllamaEmbeddingModel()
      : new LocalEmbeddingModel();
  if (settings.USE_AZURE_OPENAI_EMBEDDING)
    return new AzureOpenAIEmbeddingModel();
  return new OpenAIEmbeddingModel({ model });
}
