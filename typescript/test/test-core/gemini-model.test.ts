// GeminiModel opt-in Interactions API tests against a virtual mock of
// `@google/genai` so the suite runs without the SDK package or API credentials.

const generateContent = jest.fn();
const interactionsCreate = jest.fn();
const clientOptions: unknown[] = [];
let includeInteractions = true;

jest.mock(
  "@google/genai",
  () => ({
    GoogleGenAI: class {
      models = { generateContent };
      interactions?: { create: typeof interactionsCreate };
      constructor(options: unknown) {
        clientOptions.push(options);
        if (includeInteractions) {
          this.interactions = { create: interactionsCreate };
        }
      }
    },
  }),
  { virtual: true },
);

import { z } from "zod";
import { geminiContents, geminiInteractionsInput } from "@/models/multimodal";
import { GeminiModel } from "@/models/providers/gemini-model";
import { getModelData } from "@/models/registry";
import { MLLMImage } from "@/test-case/mllm-image";

const SampleSchema = z.object({
  field: z.number(),
});

describe("GeminiModel Interactions API", () => {
  beforeEach(() => {
    generateContent.mockReset();
    interactionsCreate.mockReset();
    clientOptions.length = 0;
    includeInteractions = true;
  });

  it("keeps generateContent as the default path", async () => {
    generateContent.mockResolvedValue({
      text: "legacy response",
      usageMetadata: {
        promptTokenCount: 100,
        candidatesTokenCount: 50,
      },
    });

    const model = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
    });
    const result = await model.generate("hello");

    expect(result.output).toBe("legacy response");
    const data = getModelData("gemini", "gemini-2.5-flash");
    expect(result.cost).toBeCloseTo(
      100 * data.inputPrice! + 50 * data.outputPrice!,
    );
    expect(generateContent).toHaveBeenCalledTimes(1);
    expect(interactionsCreate).not.toHaveBeenCalled();
  });

  it("routes opt-in calls through client.interactions.create and prices thought tokens", async () => {
    interactionsCreate.mockResolvedValue({
      output_text: "interactions response",
      usage: {
        total_input_tokens: 1000,
        total_output_tokens: 200,
        total_thought_tokens: 300,
      },
    });

    const model = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
      system_instruction: "Be concise.",
      service_tier: "flex",
      max_output_tokens: 128,
    });
    const result = await model.generate("hello world");

    expect(result.output).toBe("interactions response");
    expect(generateContent).not.toHaveBeenCalled();
    expect(interactionsCreate).toHaveBeenCalledWith({
      model: "gemini-2.5-flash",
      input: "hello world",
      store: false,
      system_instruction: "Be concise.",
      service_tier: "flex",
      generation_config: {
        temperature: 0,
        max_output_tokens: 128,
      },
    });

    const data = getModelData("gemini", "gemini-2.5-flash");
    expect(result.cost).toBeCloseTo(
      1000 * data.inputPrice! + 500 * data.outputPrice!,
    );
  });

  it("supports Zod schemas via response_format and omits default Gemini 3 temperature", async () => {
    interactionsCreate.mockResolvedValue({
      output_text: '```json\n{"field": 42}\n```',
      usage: {
        totalInputTokens: 50,
        totalOutputTokens: 10,
        totalThoughtTokens: 5,
      },
    });

    const model = new GeminiModel({
      model: "gemini-3.8-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
    });
    const result = await model.generate("return json", SampleSchema);

    expect(result.output).toEqual({ field: 42 });
    const req = interactionsCreate.mock.calls[0][0];
    expect(req.store).toBe(false);
    expect(req.generation_config).toBeUndefined();
    expect(req.response_format).toEqual({
      type: "text",
      mime_type: "application/json",
      schema: expect.objectContaining({
        type: "object",
        properties: expect.objectContaining({
          field: expect.objectContaining({ type: "number" }),
        }),
      }),
    });

    const data = getModelData("gemini", "gemini-3.8-flash");
    expect(result.cost).toBeCloseTo(
      50 * data.inputPrice! + 15 * data.outputPrice!,
    );
  });

  it("sets store=true automatically for background or previous_interaction_id", async () => {
    interactionsCreate.mockResolvedValue({ output_text: "ok" });

    const bgModel = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
      background: true,
    });
    await bgModel.generate("run async");
    expect(interactionsCreate.mock.calls[0][0].store).toBe(true);

    const chainedModel = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
      previous_interaction_id: "int_abc",
    });
    await chainedModel.generate("follow up");
    expect(interactionsCreate.mock.calls[1][0].store).toBe(true);

    const explicitFalseModel = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
      store: false,
      background: true,
    });
    await explicitFalseModel.generate("explicit");
    expect(interactionsCreate.mock.calls[2][0].store).toBe(false);
  });

  it("falls back to outputs text blocks when output_text is missing and keeps Vertex AI setup", async () => {
    interactionsCreate.mockResolvedValue({
      outputs: [
        { type: "thought", text: "hidden" },
        { type: "text", text: "Part A " },
        { type: "text", text: "Part B" },
      ],
    });

    const model = new GeminiModel({
      model: "gemini-2.5-flash",
      useVertexAI: true,
      project: "my-project",
      location: "us-central1",
      useInteractionsApi: true,
    });
    const result = await model.generate("hello");

    expect(clientOptions).toEqual([
      { vertexai: true, project: "my-project", location: "us-central1" },
    ]);
    expect(result.output).toBe("Part A Part B");
    expect(result.cost).toBe(0);

    const unknownModel = new GeminiModel({
      model: "gemini-unregistered-experimental",
      apiKey: "test-key",
      useInteractionsApi: true,
    });
    const unknownResult = await unknownModel.generate("hello");
    expect(unknownResult.cost).toBeNull();
  });

  it("throws an actionable error when the installed SDK lacks client.interactions.create", async () => {
    includeInteractions = false;

    const model = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
    });

    await expect(model.generate("hello")).rejects.toThrow(
      /client\.interactions\.create\(\)/,
    );
  });

  it("throws when schema response is not valid JSON", async () => {
    interactionsCreate.mockResolvedValue({
      output_text: "not json at all",
    });

    const model = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
    });

    await expect(model.generate("give json", SampleSchema)).rejects.toThrow(
      /valid JSON/i,
    );
  });

  it("formats multimodal images for Interactions API without altering geminiContents", async () => {
    const img = new MLLMImage({
      local: true,
      mimeType: "image/png",
      dataBase64: "iVBORw0KGgo=",
    });
    const prompt = `Look at ${img}`;

    const legacy = await geminiContents(prompt);
    expect(legacy).toEqual([
      {
        role: "user",
        parts: [
          { text: "Look at " },
          { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } },
        ],
      },
    ]);

    const interactions = await geminiInteractionsInput(prompt);
    expect(interactions).toEqual([
      { type: "text", text: "Look at " },
      { type: "image", data: "iVBORw0KGgo=", mime_type: "image/png" },
    ]);
  });
});
