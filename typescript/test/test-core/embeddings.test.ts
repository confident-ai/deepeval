import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { buildProgram } from "@/cli/index";
import {
  AzureOpenAIEmbeddingModel,
  LocalEmbeddingModel,
  OllamaEmbeddingModel,
  OpenAIEmbeddingModel,
} from "@/models";
import { initializeEmbeddingModel } from "@/models/embeddings";

const SETTINGS = [
  "USE_LOCAL_EMBEDDINGS",
  "LOCAL_EMBEDDING_API_KEY",
  "LOCAL_EMBEDDING_BASE_URL",
  "LOCAL_EMBEDDING_MODEL_NAME",
  "USE_AZURE_OPENAI_EMBEDDING",
  "AZURE_EMBEDDING_DEPLOYMENT_NAME",
  "AZURE_EMBEDDING_MODEL_NAME",
  "AZURE_OPENAI_API_KEY",
  "AZURE_OPENAI_ENDPOINT",
  "OPENAI_API_VERSION",
  "OPENAI_API_KEY",
];

describe("choosing an embedding model", () => {
  const before = { ...process.env };

  beforeEach(() => {
    for (const name of SETTINGS) delete process.env[name];
    process.env.OPENAI_API_KEY = "sk-test";
  });
  afterEach(() => {
    process.env = { ...before };
  });

  it("is OpenAI unless another was set", () => {
    expect(initializeEmbeddingModel()).toBeInstanceOf(OpenAIEmbeddingModel);
    expect(
      initializeEmbeddingModel("text-embedding-3-large").getModelName(),
    ).toBe("text-embedding-3-large (OpenAI)");
  });

  it("tells Ollama from another local server by its key", () => {
    process.env.USE_LOCAL_EMBEDDINGS = "1";
    process.env.LOCAL_EMBEDDING_MODEL_NAME = "nomic-embed-text";
    process.env.LOCAL_EMBEDDING_API_KEY = "ollama";
    expect(initializeEmbeddingModel()).toBeInstanceOf(OllamaEmbeddingModel);

    process.env.LOCAL_EMBEDDING_API_KEY = "key";
    process.env.LOCAL_EMBEDDING_BASE_URL = "http://localhost:1234/v1";
    expect(initializeEmbeddingModel()).toBeInstanceOf(LocalEmbeddingModel);
  });

  it("uses Azure, and says what it still needs", () => {
    process.env.USE_AZURE_OPENAI_EMBEDDING = "1";
    process.env.AZURE_EMBEDDING_DEPLOYMENT_NAME = "embedder";
    process.env.OPENAI_API_VERSION = "2025-01-01-preview";
    process.env.AZURE_OPENAI_API_KEY = "key";
    expect(() => initializeEmbeddingModel()).toThrow("AZURE_OPENAI_ENDPOINT");

    process.env.AZURE_OPENAI_ENDPOINT = "https://example.openai.azure.com";
    const model = initializeEmbeddingModel();
    expect(model).toBeInstanceOf(AzureOpenAIEmbeddingModel);
    expect(model.getModelName()).toBe("embedder (Azure)");
  });

  it("sees a setting that changes after the first one was read", () => {
    expect(initializeEmbeddingModel()).toBeInstanceOf(OpenAIEmbeddingModel);
    process.env.USE_LOCAL_EMBEDDINGS = "1";
    process.env.LOCAL_EMBEDDING_API_KEY = "ollama";
    process.env.LOCAL_EMBEDDING_MODEL_NAME = "nomic-embed-text";
    expect(initializeEmbeddingModel()).toBeInstanceOf(OllamaEmbeddingModel);
    delete process.env.USE_LOCAL_EMBEDDINGS;
    expect(initializeEmbeddingModel()).toBeInstanceOf(OpenAIEmbeddingModel);
  });

  it("asks for numbers, which some servers send whatever they're asked", async () => {
    let body: Record<string, unknown> = {};
    const model = new OpenAIEmbeddingModel({
      extraParams: { dimensions: 2 },
      clientOptions: {
        fetch: async (_url: string, request: { body: string }) => {
          body = JSON.parse(request.body);
          return new Response(
            JSON.stringify({ data: [{ index: 0, embedding: [0.5, 0.25] }] }),
            { headers: { "content-type": "application/json" } },
          );
        },
      },
    });
    expect(await model.embedText("hi")).toEqual([0.5, 0.25]);
    expect(body).toMatchObject({ encoding_format: "float", dimensions: 2 });
  });

  it("uses what the CLI saved in an earlier process", () => {
    const cwd = process.cwd();
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "embeddings-"));
    fs.mkdirSync(path.join(folder, ".deepeval"));
    fs.writeFileSync(
      path.join(folder, ".deepeval", ".deepeval"),
      JSON.stringify({ AZURE_EMBEDDING_DEPLOYMENT_NAME: "saved" }),
    );
    process.env.AZURE_OPENAI_API_KEY = "key";
    process.env.AZURE_OPENAI_ENDPOINT = "https://example.openai.azure.com/";
    process.env.OPENAI_API_VERSION = "2025-01-01-preview";
    try {
      process.chdir(folder);
      expect(new AzureOpenAIEmbeddingModel().getModelName()).toBe(
        "saved (Azure)",
      );
    } finally {
      process.chdir(cwd);
      fs.rmSync(folder, { recursive: true, force: true });
    }
  });

  it("has a command to set and unset each provider", () => {
    const names = buildProgram().commands.map((command) => command.name());
    for (const id of [
      "azure-openai-embedding",
      "ollama-embeddings",
      "local-embeddings",
    ])
      expect(names).toEqual(
        expect.arrayContaining([`set-${id}`, `unset-${id}`]),
      );
  });
});
