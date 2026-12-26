import { z } from "zod";
import { GeminiModel } from "@/models/providers/gemini-model";
import { geminiInteractionInput } from "@/models/multimodal";
import { MLLMImage } from "@/test-case/mllm-image";

describe("Gemini Interactions API", () => {
  function createModel(options: Record<string, unknown> = {}) {
    const model = new GeminiModel({
      model: "gemini-2.5-flash",
      apiKey: "test-key",
      useInteractionsApi: true,
      costPerInputToken: 0.1,
      costPerOutputToken: 0.2,
      ...options,
    } as any);
    const create = jest.fn().mockResolvedValue({
      output_text: "42",
      usage: { total_input_tokens: 10, total_output_tokens: 4, total_thought_tokens: 2 },
    });
    (model as any).client = { interactions: { create } };
    return { model, create };
  }

  it("defaults to stateless interactions and includes thought tokens in output cost", async () => {
    const { model, create } = createModel({ service_tier: "priority" });
    const result = await model.generate("What is 6 times 7?");
    expect(create).toHaveBeenCalledWith(expect.objectContaining({
      model: "gemini-2.5-flash", input: "What is 6 times 7?", store: false, service_tier: "priority",
    }));
    expect(result).toEqual({ output: "42", cost: 2.2 });
  });

  it("maps Zod schemas to JSON response format and parses output", async () => {
    const { model, create } = createModel();
    const schema = z.object({ answer: z.number() });
    create.mockResolvedValueOnce({ output_text: '{"answer":42}', usage: {} });
    const result = await model.generate("Return an answer", schema);
    expect(create).toHaveBeenCalledWith(expect.objectContaining({
      response_format: z.toJSONSchema(schema, { unrepresentable: "any" }),
    }));
    expect(result.output).toEqual({ answer: 42 });
  });

  it("stores background interactions", async () => {
    const { model, create } = createModel({ background: true });
    await model.generate("Run this in the background");
    expect(create).toHaveBeenCalledWith(expect.objectContaining({ background: true, store: true }));
  });

  it.each([
    { background: true, store: false },
    { previous_interaction_id: "interaction-123", store: false },
  ])("rejects store=false with stateful Interactions options: %o", async (options) => {
    const { model, create } = createModel(options);
    await expect(model.generate("Run this")).rejects.toThrow(/requires store=true/);
    expect(create).not.toHaveBeenCalled();
  });

  it("reports when the installed SDK does not expose interactions.create", async () => {
    const { model } = createModel();
    (model as any).client = {};
    await expect(model.generate("hello")).rejects.toThrow(/interactions.create/);
  });

  it("converts image slugs into Interactions image content blocks", async () => {
    const image = new MLLMImage({
      dataBase64: "aW1hZ2U=",
      mimeType: "image/png",
    });
    const input = await geminiInteractionInput(`Describe this: ${image}`);
    expect(input).toEqual([
      { type: "text", text: "Describe this: " },
      { type: "image", data: "aW1hZ2U=", mime_type: "image/png" },
    ]);
  });

  it("keeps GenerateContent as the default", async () => {
    const model = new GeminiModel({ model: "gemini-2.5-flash", apiKey: "test-key" });
    const generateContent = jest.fn().mockResolvedValue({ text: "legacy response", usageMetadata: { promptTokenCount: 2, candidatesTokenCount: 3 } });
    (model as any).client = { models: { generateContent } };
    const result = await model.generate("hello");
    expect(result.output).toBe("legacy response");
    expect(generateContent).toHaveBeenCalledTimes(1);
  });
});
