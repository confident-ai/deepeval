import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { Api } from "@/confident/api";
import {
  ConversationalGolden,
  EvaluationDataset,
  Golden,
  Persona,
} from "@/dataset";
import { processHyperparameters } from "@/evaluate/hyperparameters";
import { Prompt, PromptMessage, Tool, ToolMode } from "@/prompt";
import { MLLMImage, RetrievedContextData, ToolCall, Turn } from "@/test-case";

const send = jest.spyOn(Api.prototype, "sendRequest");
const body = () => send.mock.calls.at(-1)![2];

beforeEach(() => {
  process.env.CONFIDENT_API_KEY = "key";
  process.env.DEEPEVAL_FILE_SYSTEM = "READ_ONLY";
  send.mockReset();
  send.mockResolvedValue({ data: { promptId: "p", hash: "h" } });
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "warn").mockImplementation(() => {});
});
afterAll(() => {
  delete process.env.CONFIDENT_API_KEY;
  delete process.env.DEEPEVAL_FILE_SYSTEM;
});

const image = () =>
  new MLLMImage({ dataBase64: "aGk=", mimeType: "image/png" });
const uploaded = {
  url: "",
  local: true,
  mimeType: "image/png",
  dataBase64: "aGk=",
};

describe("goldens", () => {
  test("a push has every field Confident AI stores, and no other", async () => {
    const picture = image();
    const golden = new Golden({
      id: "local",
      name: "local",
      input: `What is ${picture}?`,
      retrievalContext: [
        new RetrievedContextData({ context: "text", source: "a.md" }),
      ],
      tags: ["a"],
      sourceFiles: ["a.md"],
      expectedLabels: { topic: "x" },
      additionalMetadata: { _id: 1 },
    });
    await new EvaluationDataset({ goldens: [golden] }).push({ alias: "d" });
    expect(body()).toEqual({
      finalized: true,
      goldens: [
        {
          input: `What is ${picture}?`,
          retrievalContext: ["text"],
          tags: ["a"],
          sourceFiles: ["a.md"],
          additionalMetadata: { _id: 1 },
          imagesMapping: { [picture.id]: uploaded },
        },
      ],
    });
  });

  test("a persona is pushed as its text, with images from turns", async () => {
    const picture = image();
    const golden = new ConversationalGolden({
      scenario: "s",
      persona: new Persona({ name: "Jo", characteristics: "Impatient" }),
      turns: [new Turn({ role: "user", content: `${picture}` })],
    });
    await new EvaluationDataset({ goldens: [golden] }).push({ alias: "d" });
    const [pushed] = body().conversationalGoldens;
    expect(pushed).not.toHaveProperty("persona");
    expect(pushed.userDescription).toBe("Impatient");
    expect(pushed.imagesMapping).toEqual({ [picture.id]: uploaded });
  });

  test("a pull keeps token counts, tags and source files", async () => {
    const stored = {
      id: "g",
      input: "i",
      actualOutput: null,
      tokenCost: 0,
      inputTokenCount: 1,
      outputTokenCount: 2,
      tags: ["a"],
      sourceFiles: ["a.md"],
    };
    send.mockResolvedValue({ data: { id: "d", goldens: [stored] } });
    const dataset = new EvaluationDataset<Golden[]>();
    await dataset.pull({ alias: "a" });
    const { actualOutput, ...rest } = stored;
    expect(dataset.goldens[0]).toMatchObject(rest);
    expect(dataset.goldens[0].actualOutput).toBeUndefined();
    expect(actualOutput).toBeNull();
  });

  test("a pull's version goes with its goldens", async () => {
    send.mockResolvedValue({
      data: { id: "d", version: "00.00.02", goldens: [{ input: "i" }] },
    });
    const dataset = new EvaluationDataset<Golden[]>();
    await dataset.pull({ alias: "a" });
    expect(dataset.goldens[0]).toMatchObject({
      _datasetId: "d",
      _datasetVersion: "00.00.02",
    });
  });

  test("a public dataset can be pulled", async () => {
    send.mockResolvedValue({ data: { id: "d", goldens: [] } });
    await new EvaluationDataset().pull({ alias: "a", public: true });
    expect(send.mock.calls[0][3]).toMatchObject({ public: "true" });
  });

  test("a dataset's own API key is enough to pull", async () => {
    delete process.env.CONFIDENT_API_KEY;
    send.mockResolvedValue({ data: { id: "d", goldens: [] } });
    const dataset = new EvaluationDataset({ confidentApiKey: "other" });
    await dataset.pull({ alias: "a" });
    expect(send).toHaveBeenCalledTimes(1);
  });

  test.each(["csv", "json", "jsonl"] as const)(
    "%s files keep every field",
    async (fileType) => {
      const directory = fs.mkdtempSync(path.join(os.tmpdir(), "goldens-"));
      const labels = {
        tags: ["a", "b"],
        sourceFiles: ["a.md"],
        expectedLabels: { topic: ["x", "y"] },
      };
      const goldens = [
        [new Golden({ input: "i", ...labels })],
        [
          new ConversationalGolden({
            scenario: "s",
            persona: new Persona({ name: "Jo", characteristics: "Impatient" }),
            expectedTools: [new ToolCall({ name: "search" })],
            ...labels,
          }),
        ],
      ];
      for (const [index, each] of goldens.entries()) {
        const saved = new EvaluationDataset();
        each.forEach((golden) => saved.addGolden(golden));
        const filePath = await saved.saveAs({
          fileType,
          directory,
          fileName: String(index),
        });
        const loaded = new EvaluationDataset();
        const load = {
          csv: loaded.addGoldensFromCSV,
          json: loaded.addGoldensFromJSON,
          jsonl: loaded.addGoldensFromJSONL,
        }[fileType];
        const [golden] = await load.call(loaded, { filePath });
        expect(golden).toMatchObject(labels);
        if (golden instanceof ConversationalGolden) {
          expect(golden.persona?.name).toBe("Jo");
          expect(golden.expectedTools?.[0].name).toBe("search");
        }
      }
    },
  );
});

describe("prompts", () => {
  const call = {
    id: "call_1",
    type: "function" as const,
    function: { name: "search", arguments: '{"q":"refunds"}' },
  };

  test("tool calls survive a pull, a push and interpolate()", async () => {
    const messages = [
      { role: "assistant", content: "", tool_calls: [call] },
      { role: "tool", content: "Hi {name}", tool_call_id: "call_1" },
    ];
    send.mockResolvedValue({ data: { type: "LIST", hash: "h", messages } });
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull({ refresh: 0, defaultToCache: false });
    expect(prompt.interpolate({ name: "Jo" })).toEqual([
      messages[0],
      { ...messages[1], content: "Hi Jo" },
    ]);
    await prompt.push();
    expect(body().messages).toEqual(messages);
  });

  test("a tool call can be written without the OpenAI wrapping", () => {
    const message = new PromptMessage({
      role: "assistant",
      content: "",
      tool_calls: [
        { id: "call_1", name: "search", arguments: { q: "refunds" } },
      ],
    });
    expect(message.tool_calls).toEqual([call]);
  });

  test("a prompt written in code works without a push", () => {
    const prompt = new Prompt({ textTemplate: "Hi {name}" });
    expect(prompt.interpolate({ name: "Jo" })).toBe("Hi Jo");
    // It has no commit for a test run to link to.
    expect(processHyperparameters({ prompt })).toEqual({});
    expect(
      () => new Prompt({ textTemplate: "a", messagesTemplate: [] }),
    ).toThrow(TypeError);
  });

  test("a push sends what the prompt has, in the v2 format", async () => {
    const picture = image();
    const prompt = new Prompt({
      alias: "a",
      textTemplate: `See ${picture}`,
      modelSettings: { name: "gpt-4.1" },
      outputSchema: { name: "Reply", fields: { answer: "string" } },
      interpolationType: "MUSTACHE",
    });
    await prompt.push({
      commitMessage: "First",
      tools: [
        new Tool({
          name: "search",
          description: "Search",
          mode: ToolMode.STRICT,
          version: "00.00.02",
          structuredSchema: { name: "Input", fields: { q: "string" } },
        }),
      ],
    });
    const object = (property: string) => ({
      type: "object",
      properties: { [property]: { type: "string" } },
      additionalProperties: false,
      required: [property],
    });
    expect(send.mock.calls[0][1]).toBe("/v2/prompts");
    expect(body()).toEqual({
      alias: "a",
      text: `See ${picture}`,
      interpolationType: "MUSTACHE",
      modelSettings: { name: "gpt-4.1" },
      outputType: "SCHEMA",
      outputSchema: { title: "Reply", ...object("answer") },
      tools: [
        {
          name: "search",
          description: "Search",
          mode: "STRICT",
          version: "00.00.02",
          schema: object("q"),
        },
      ],
      commitMessage: "First",
      imagesMapping: { [picture.id]: uploaded },
    });
    expect(processHyperparameters({ prompt })).toEqual({
      prompt: { id: "h", type: "TEXT" },
    });
    // Its own schema would turn the output type back into `SCHEMA`.
    await prompt.push({ outputType: "TEXT" });
    expect(body().outputSchema).toBeUndefined();
  });
});
