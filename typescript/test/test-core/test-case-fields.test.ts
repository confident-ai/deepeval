import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { Audio, ConversationalTestCase, LLMTestCase, Turn } from "@/test-case";
import { AnswerRelevancyMetric, BaseMetric } from "@/metrics";
import { MissingTestCaseParamsError } from "@/errors";
import { buildTestCaseEntry } from "@/evaluate/confident";
import { expectationEvidence } from "@/evaluate/expectations";
import { runMetric } from "@/evaluate/evaluate";
import { DEFAULT_ERROR_CONFIG } from "@/evaluate/configs";
import { DeepEvalBaseLLM } from "@/models";

const BYTES = Buffer.from("not really audio");
const BASE64 = BYTES.toString("base64");
const audio = () => Audio.fromBytes(BYTES, { mimeType: "audio/wav" });

class FakeModel extends DeepEvalBaseLLM {
  async generate<T>(): Promise<any> {
    return { output: "" as T, cost: null, inputTokens: 10, outputTokens: 3 };
  }
  getModelName(): string {
    return "fake";
  }
}

class TwoCallMetric extends BaseMetric {
  constructor() {
    super(0.5, { showIndicator: false });
    this.model = new FakeModel("fake");
  }
  async measure(): Promise<number> {
    await this.startProgress();
    for (let i = 0; i < 2; i++) {
      const { output: _output, ...usage } = await this.model!.generate("");
      this.accrueUsage(usage);
    }
    this.score = 1;
    this.isSuccessful();
    return 1;
  }
}

describe("LLMTestCase", () => {
  test("actualOutput is optional, but still required by metrics that need it", async () => {
    const testCase = new LLMTestCase({ input: "q", retrievalContext: ["c"] });
    expect(testCase.actualOutput).toBeUndefined();
    const metric = new AnswerRelevancyMetric({
      model: new FakeModel("fake"),
      showIndicator: false,
    });
    await expect(metric.measure(testCase)).rejects.toThrow(
      MissingTestCaseParamsError,
    );
  });

  test("tags, metadata, comments and token counts are uploaded", () => {
    const fields = {
      tags: ["a"],
      metadata: { tier: "free" },
      comments: "note",
      tokenCost: 0.1,
      inputTokenCount: 5,
      outputTokenCount: 6,
      completionTime: 1.5,
    };
    const testCase = new LLMTestCase({
      input: "q",
      expectedLabels: { intent: "refund" },
      ...fields,
    });
    expect(testCase.expectedLabels).toEqual({ intent: "refund" });
    const { entry } = buildTestCaseEntry(
      { testCase, metricsData: [], runDuration: 0 },
      0,
    );
    expect(entry).toMatchObject(fields);
  });
});

describe.each([
  ["LLMTestCase", (p: object) => new LLMTestCase({ input: "q", ...p })],
  ["Turn", (p: object) => new Turn({ role: "user", content: "hi", ...p })],
  [
    "ConversationalTestCase",
    (p: object) =>
      new ConversationalTestCase({
        turns: [new Turn({ role: "user", content: "hi" })],
        ...p,
      }),
  ],
])("metadata on %s", (_name, create) => {
  test("the old name still works, both ways", () => {
    const created = create({ additionalMetadata: { a: 1 } });
    expect(created.metadata).toEqual({ a: 1 });
    expect(created.additionalMetadata).toEqual({ a: 1 });
    created.additionalMetadata = { b: 2 };
    expect(created.metadata).toEqual({ b: 2 });
    expect(JSON.parse(JSON.stringify(created)).metadata).toEqual({ b: 2 });
  });
});

describe("Audio", () => {
  let directory: string;
  beforeEach(() => {
    directory = fs.mkdtempSync(path.join(os.tmpdir(), "audio-"));
  });
  afterEach(() => fs.rmSync(directory, { recursive: true, force: true }));

  test("reads a local file", async () => {
    const file = path.join(directory, "call.mp3");
    fs.writeFileSync(file, BYTES);
    const loaded = new Audio({ url: file, startTime: 0 });
    expect(loaded).toMatchObject({
      mimeType: "audio/mpeg",
      filename: "call.mp3",
      local: true,
      dataBase64: BASE64,
      startTime: 0,
    });
    expect(await loaded.getBytes()).toEqual(BYTES);
  });

  test("keeps the metadata given with raw bytes", async () => {
    const metadata = {
      mimeType: "audio/pcm",
      sampleRate: 24000,
      encoding: "pcm",
      duration: 2,
      startTime: 1,
    };
    const created = Audio.fromBytes(new Uint8Array(BYTES), metadata);
    expect(created).toMatchObject(metadata);
    expect(await created.getBytes()).toEqual(BYTES);
  });

  test("a link isn't downloaded until its bytes are needed", () => {
    const remote = new Audio({ url: "https://example.com/a/call.flac?x=1" });
    expect(remote).toMatchObject({
      mimeType: "audio/flac",
      filename: "call.flac",
      local: false,
    });
    expect(remote.dataBase64).toBeUndefined();
  });

  test.each([
    [{}],
    [{ url: "missing.wav" }],
    [{ dataBase64: BASE64 }],
    [{ dataBase64: BASE64, mimeType: "audio/wav", startTime: -1 }],
  ])("rejects %j", (params) => {
    expect(() => new Audio(params)).toThrow();
  });
});

describe("voice test cases", () => {
  const turn = () =>
    new Turn({
      role: "assistant",
      content: "hello",
      audio: audio(),
      latencyMs: 250,
      interrupted: false,
      providerTranscript: "helo",
      metadata: { source: "docs" },
    });

  test("are marked as voice by any audio", () => {
    const plain = new Turn({ role: "user", content: "hi" });
    const voice = (params: object) =>
      new ConversationalTestCase({ turns: [plain], ...params }).voice;
    expect(voice({})).toBe(false);
    expect(voice({ audio: audio() })).toBe(true);
    expect(voice({ turns: [plain, turn()] })).toBe(true);
  });

  test("audio is never uploaded, stringified or shown to a judge", () => {
    const testCase = new ConversationalTestCase({
      turns: [turn()],
      audio: audio(),
      tags: ["t"],
      context: ["c"],
    });
    expect(testCase.agentChannel).toBe("right");
    const { entry } = buildTestCaseEntry(
      { testCase, metricsData: [], runDuration: 0 },
      0,
    );
    expect(entry).toMatchObject({
      tags: ["t"],
      context: ["c"],
      turns: [{ metadata: { source: "docs" } }],
    });
    const evidence = JSON.stringify(expectationEvidence(testCase));
    for (const text of [
      JSON.stringify(entry),
      JSON.stringify(testCase),
      evidence,
    ])
      expect(text).not.toContain(BASE64);
    expect(evidence).toContain("latencyMs");
    expect(evidence).not.toContain('helo"');
  });
});

describe("token counts", () => {
  const testCase = new LLMTestCase({ input: "q", actualOutput: "a" });

  test("add up over one measure, and start again for the next", async () => {
    const metric = new TwoCallMetric();
    for (let i = 0; i < 2; i++) {
      await metric.measure();
      expect(metric).toMatchObject({ inputTokens: 20, outputTokens: 6 });
      // Unpriced, which doesn't make the token counts unknown.
      expect(metric.evaluationCost).toBeUndefined();
    }
  });

  test("are uploaded with the metric", async () => {
    const data = await runMetric(
      new TwoCallMetric(),
      testCase,
      DEFAULT_ERROR_CONFIG,
      () => {},
      { useCache: false, writeCache: false },
    );
    const { entry } = buildTestCaseEntry(
      { testCase, metricsData: [data], runDuration: 0 },
      0,
    );
    expect(entry.metricsData).toMatchObject([
      { inputTokenCount: 20, outputTokenCount: 6 },
    ]);
  });
});
