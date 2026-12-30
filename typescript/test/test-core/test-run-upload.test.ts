import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { Api } from "@/confident/api";
import { EvaluationDataset, Golden, getCurrentGolden } from "@/dataset";
import {
  buildTestCaseEntry,
  postPersistedTestRun,
  type PersistedCase,
} from "@/evaluate/confident";
import { finishTestRun } from "@/evaluate/test-run/finish";
import { resolveHyperparameters } from "@/evaluate/hyperparameters";
import type { MetricData } from "@/evaluate/types";
import { ModelProvider, Prompt, type ModelSettings } from "@/prompt";
import { ConversationalTestCase, LLMTestCase, Turn } from "@/test-case";

type Body = Record<string, any>;

const originalCwd = process.cwd();
const originalEnv = { ...process.env };
let directory: string;
let sent: { method: string; body: Body }[];
let send: jest.SpyInstance;

const write = (name: string, contents: string) => {
  const file = path.join(directory, name);
  fs.writeFileSync(file, contents);
  return file;
};
const scored = (name: string, score: number): MetricData =>
  ({
    name,
    score,
    success: score >= 0.5,
    threshold: 0.5,
    strictMode: false,
    flaky: false,
    skipped: false,
  }) as MetricData;
const cases = (count: number, extra = {}): PersistedCase[] =>
  Array.from({ length: count }, (_, i) =>
    buildTestCaseEntry(
      {
        testCase: new LLMTestCase({ input: `${i}`, actualOutput: "" }),
        metricsData: [],
        runDuration: 0,
        ...extra,
      },
      i,
    ),
  );

beforeEach(() => {
  directory = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "up-")));
  process.chdir(directory);
  process.env.CONFIDENT_API_KEY = "key";
  delete process.env.CONFIDENT_TEST_CASE_BATCH_SIZE;
  sent = [];
  send = jest
    .spyOn(Api.prototype, "sendRequest")
    .mockImplementation(async (method, _endpoint, body) => {
      sent.push({ method, body });
      return { data: { id: "run", hash: "abc" }, link: "https://run" };
    });
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "warn").mockImplementation(() => {});
});
afterEach(() => {
  jest.restoreAllMocks();
  process.chdir(originalCwd);
  process.env = { ...originalEnv };
  fs.rmSync(directory, { recursive: true, force: true });
});

describe("uploading a test run", () => {
  test("a large one is sent in batches", async () => {
    const conversation = buildTestCaseEntry(
      {
        testCase: new ConversationalTestCase({
          turns: [new Turn({ role: "user", content: "hi" })],
        }),
        metricsData: [],
        runDuration: 0,
      },
      0,
    );
    await postPersistedTestRun([...cases(90), conversation], 1);
    // Confident AI refuses a run with both kinds, so they're one each.
    expect(sent.map(({ method }) => method)).toEqual([
      "POST",
      "PUT",
      "PUT",
      "POST",
    ]);
    expect(sent.map(({ body }) => body.testCases.length)).toEqual([
      40, 40, 10, 0,
    ]);
    expect(sent[3].body.conversationalTestCases).toHaveLength(1);
    expect(sent[3].body.testPassed).toBe(1);
    expect(sent[1].body).toMatchObject({
      testRunId: "run",
      conversationalTestCases: [],
    });
    process.env.CONFIDENT_TEST_CASE_BATCH_SIZE = "100";
    sent = [];
    await postPersistedTestRun(cases(90), 1);
    expect(sent).toHaveLength(1);
    process.env.CONFIDENT_TEST_CASE_BATCH_SIZE = "-1";
    sent = [];
    await postPersistedTestRun(cases(90), 1);
    expect(sent).toHaveLength(3);
  });

  test("a failure is thrown, once the results are saved", async () => {
    send.mockRejectedValue(new Error("invalid key"));
    await expect(finishTestRun(cases(1), 1)).rejects.toThrow("invalid key");
    expect(fs.existsSync(".deepeval")).toBe(true);
  });

  test("a failed component fails its case, and a skipped metric isn't sent", () => {
    const entry = (extra: object) =>
      buildTestCaseEntry(
        {
          testCase: new LLMTestCase({ input: "i", actualOutput: "o" }),
          metricsData: [{ ...scored("Correct", 1), skipped: true }],
          runDuration: 0,
          ...extra,
        },
        0,
      ).entry;
    expect(entry({})).toMatchObject({ success: true, metricsData: [] });
    expect(entry({ componentFailed: true }).success).toBe(false);
  });

  test("components' scores are sent by the kind and name of their span", async () => {
    const skipped = { name: "Skipped", success: true };
    const trace = {
      toolSpans: [{ name: "search", metricsData: [scored("Useful", 1)] }],
      baseSpans: [{ name: "step", metricsData: [skipped] }],
    };
    const metricsData = [scored("Correct", 0)];
    await postPersistedTestRun(cases(1, { trace, metricsData }), 1);
    const useful = {
      metric: "Useful",
      scores: [1],
      passes: 1,
      fails: 0,
      errors: 0,
    };
    const { metricsScores, traceMetricsScores } = sent[0].body;
    expect(metricsScores).toHaveLength(2);
    expect(metricsScores[1]).toEqual(useful);
    expect(traceMetricsScores).toEqual({
      agent: {},
      tool: { search: { Useful: useful } },
      retriever: {},
      llm: {},
      base: {},
    });
    sent = [];
    await postPersistedTestRun(cases(1, { metricsData }), 1);
    expect(sent[0].body.traceMetricsScores).toBeUndefined();
  });

  test("a case is named after its test, and the run after when it started", async () => {
    await postPersistedTestRun(cases(1, { testName: "refund policy" }), 1);
    expect(sent[0].body.testCases[0].name).toBe("refund policy");
    expect(sent[0].body.identifier).toMatch(/^Deepeval Run /);
  });
});

test("a prompt that's only in code is pushed, to refer to it", async () => {
  const prompt = new Prompt({ alias: "a", textTemplate: "hi" });
  expect(await resolveHyperparameters({ prompt, model: "m" })).toEqual({
    prompt: { id: "abc", type: "TEXT" },
    model: "m",
  });
  expect(sent).toHaveLength(1);
});

test("a prompt's settings are checked before they're sent", async () => {
  const push = (modelSettings: ModelSettings) =>
    new Prompt({ alias: "a" }).push({ text: "hi", modelSettings });
  await expect(push({ verbosity: "loud" as never })).rejects.toThrow("HIGH");
  expect(sent).toHaveLength(0);
  // Confident AI can have providers this version doesn't know.
  await push({ provider: "NEW_PROVIDER" });
  await push({ provider: ModelProvider.OPEN_AI });
  expect(sent).toHaveLength(2);
});

describe("dataset files", () => {
  test("expectations can be read by either SDK", async () => {
    const dataset = new EvaluationDataset({
      goldens: [new Golden({ input: "i", expectations: { must: ["a"] } })],
    });
    const file = await dataset.saveAs({ fileType: "json", directory });
    const [record] = JSON.parse(fs.readFileSync(file, "utf-8"));
    expect(record.expectations).toEqual({
      must: ["a"],
      must_not: [],
      model: null,
      eval_mode: null,
    });
    const [golden] = await new EvaluationDataset().addGoldensFromJSON({
      filePath: file,
    });
    expect(golden.expectations?.must).toEqual(["a"]);
  });

  test("a CSV can have one column, or rows that end early", async () => {
    const inputs = write("one.csv", "input\nhello\nworld\n");
    expect(
      await new EvaluationDataset().addGoldensFromCSV({ filePath: inputs }),
    ).toHaveLength(2);
    const short = write(
      "short.csv",
      "input,expected_output,persona,context\na,b\n",
    );
    const [golden] = await new EvaluationDataset().addGoldensFromCSV({
      filePath: short,
    });
    expect(golden).toMatchObject({ input: "a", expectedOutput: "b" });
  });

  test("no tools called isn't the same as not knowing", async () => {
    const filePath = write(
      "cases.csv",
      'input,actual_output,expected_output,tools_called,context\na,b,,,"x | y||z"\n',
    );
    const [testCase] = await new EvaluationDataset().addTestCasesFromCSV({
      filePath,
    });
    expect(testCase.toolsCalled).toEqual([]);
    expect(testCase.expectedTools).toBeUndefined();
    expect(testCase.expectedOutput).toBeUndefined();
    expect(testCase.context).toEqual(["x ", " y", "", "z"]);
    const json = write(
      "cases.json",
      JSON.stringify([{ input: "a", actual_output: "b", tools_called: null }]),
    );
    const [fromJson] = await new EvaluationDataset().addTestCasesFromJSON({
      filePath: json,
    });
    expect(fromJson.toolsCalled).toEqual([]);
  });
});

describe("evalsIterator", () => {
  test("a dataset with no goldens is refused", async () => {
    const iterate = async () => {
      for await (const _ of new EvaluationDataset().evalsIterator());
    };
    await expect(iterate()).rejects.toThrow("no goldens");
  });

  test("getCurrentGolden is the one of the turn", async () => {
    const goldens = [new Golden({ input: "a" })];
    let seen: unknown;
    const displayConfig = { showIndicator: false, printResults: false };
    const dataset = new EvaluationDataset({ goldens });
    for await (const _ of dataset.evalsIterator({ displayConfig })) {
      seen = getCurrentGolden();
      break;
    }
    expect(seen).toBe(goldens[0]);
  });
});
