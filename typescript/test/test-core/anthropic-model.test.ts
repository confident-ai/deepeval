// What AnthropicModel sends across `@anthropic-ai/sdk` majors, against a
// virtual mock of the SDK so the suite needs neither the package nor a key.
// SDK 1.0 moved to API version 2026-10-21, which rejects `temperature`,
// `top_p` and `top_k` with a 400.

const mockCreate = jest.fn(async (_body: Record<string, unknown>) => ({
  content: [{ type: "text", text: "ok" }],
  usage: { input_tokens: 1, output_tokens: 1 },
}));
const mockSdk = { version: "1.25.0" };

jest.mock(
  "@anthropic-ai/sdk",
  () => ({
    __esModule: true,
    default: class {
      messages = { create: mockCreate };
    },
  }),
  { virtual: true },
);
jest.mock(
  "@anthropic-ai/sdk/version",
  () => ({
    get VERSION() {
      return mockSdk.version;
    },
  }),
  { virtual: true },
);

import { AnthropicModel } from "@/models/providers/anthropic-model";

const sentBodies = () => mockCreate.mock.calls.map(([body]) => body);

describe("AnthropicModel sampling parameters", () => {
  let warn: jest.SpyInstance;

  beforeEach(() => {
    mockCreate.mockClear();
    mockSdk.version = "1.25.0";
    process.env.ANTHROPIC_API_KEY = "sk-ant-test";
    delete process.env.TEMPERATURE;
    warn = jest.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    warn.mockRestore();
    delete process.env.ANTHROPIC_API_KEY;
  });

  it("sends no default temperature on SDK 1.x", async () => {
    const model = new AnthropicModel({ model: "claude-sonnet-4-6" });
    await model.generate("hi");

    expect(sentBodies()[0]).not.toHaveProperty("temperature");
    expect(warn).not.toHaveBeenCalled();
  });

  it("drops a configured temperature on SDK 1.x and warns once", async () => {
    const model = new AnthropicModel({
      model: "claude-sonnet-4-6",
      temperature: 0,
    });
    await model.generate("hi");
    await model.generate("hi");

    for (const body of sentBodies()) {
      expect(body).not.toHaveProperty("temperature");
    }
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("drops TEMPERATURE, top_p and top_k on SDK 1.x", async () => {
    process.env.TEMPERATURE = "0.2";
    const model = new AnthropicModel({
      model: "claude-sonnet-4-6",
      top_p: 0.9,
      top_k: 5,
    });
    await model.generate("hi");

    const body = sentBodies()[0];
    expect(body).not.toHaveProperty("temperature");
    expect(body).not.toHaveProperty("top_p");
    expect(body).not.toHaveProperty("top_k");
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("keeps the default temperature of 0 on SDK 0.x", async () => {
    mockSdk.version = "0.137.0";
    const model = new AnthropicModel({ model: "claude-sonnet-4-6", top_p: 1 });
    await model.generate("hi");

    expect(sentBodies()[0]).toMatchObject({ temperature: 0, top_p: 1 });
    expect(warn).not.toHaveBeenCalled();
  });
});
