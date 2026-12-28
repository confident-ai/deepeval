import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { evaluate, TestRunResultDisplay } from "@/index";
import { EvaluationDataset, Golden } from "@/dataset";
import { BaseMetric } from "@/metrics";
import { canCopyMetric, copyMetric } from "@/metrics/copy";
import { LLMTestCase } from "@/test-case";
import { observe, updateCurrentTrace } from "@/tracing";
import { mapWithConcurrency } from "@/env-flags";
import { traceManager } from "@/tracing/tracing";

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const QUIET = { showIndicator: false, printResults: false };
const NO_CACHE = { useCache: false, writeCache: false };

let running = 0;
let peak = 0;

/** Passes when the answer is the input repeated, after a wait to overlap in. */
class EchoMetric extends BaseMetric {
  constructor() {
    super(1, { showIndicator: false });
  }
  async measure(testCase: LLMTestCase): Promise<number> {
    peak = Math.max(peak, ++running);
    this.reason = testCase.input;
    await wait(testCase.input === "0" ? 30 : 5);
    this.score = testCase.actualOutput === `${this.reason}!` ? 1 : 0;
    this.isSuccessful();
    running--;
    return this.score;
  }
  get name() {
    return "Echo";
  }
}

const cases = (count: number) =>
  Array.from(
    { length: count },
    (_, i) => new LLMTestCase({ input: `${i}`, actualOutput: `${i}!` }),
  );

const originalCwd = process.cwd();
const originalEnv = { ...process.env };
let directory: string;

beforeEach(() => {
  running = peak = 0;
  directory = fs.mkdtempSync(path.join(os.tmpdir(), "evaluate-configs-"));
  process.chdir(directory);
  delete process.env.CONFIDENT_API_KEY;
  delete process.env.DEEPEVAL_RESULTS_FOLDER;
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  jest.restoreAllMocks();
  process.chdir(originalCwd);
  process.env = { ...originalEnv };
  fs.rmSync(directory, { recursive: true, force: true });
});

describe("asyncConfig", () => {
  test("test cases overlap without mixing up their results", async () => {
    const metric = new EchoMetric();
    const { testResults } = await evaluate(cases(6), [metric], {
      asyncConfig: { maxConcurrent: 3 },
      displayConfig: QUIET,
      cacheConfig: NO_CACHE,
    });
    expect(peak).toBe(3);
    expect(testResults.map((r) => r.input)).toEqual([
      "0",
      "1",
      "2",
      "3",
      "4",
      "5",
    ]);
    for (const result of testResults) {
      expect(result.success).toBe(true);
      expect(result.metricsData?.[0].reason).toBe(result.input);
    }
    expect(metric.reason).toBe("5");
  });

  test("1 evaluates one at a time", async () => {
    await evaluate(cases(3), [new EchoMetric()], {
      asyncConfig: { maxConcurrent: 1 },
      displayConfig: QUIET,
      cacheConfig: NO_CACHE,
    });
    expect(peak).toBe(1);
  });

  test("a metric that can't be copied is never run twice at once", async () => {
    class PrivateMetric extends EchoMetric {
      #calls = 0;
      async measure(testCase: LLMTestCase) {
        this.#calls++;
        return super.measure(testCase);
      }
      get calls() {
        return this.#calls;
      }
    }
    const metric = new PrivateMetric();
    expect(canCopyMetric(metric)).toBe(false);
    expect(canCopyMetric(new EchoMetric())).toBe(true);
    await evaluate(cases(3), [metric], {
      displayConfig: QUIET,
      cacheConfig: NO_CACHE,
    });
    expect(peak).toBe(1);
    expect(metric.calls).toBe(3);
  });

  test("copies don't share nested state", async () => {
    class StatefulMetric extends EchoMetric {
      state = { answers: [] as string[], byInput: new Map<string, string[]>() };
      async measure(testCase: LLMTestCase) {
        this.state.answers = [];
        this.state.byInput.clear();
        this.state.answers.push(testCase.input);
        this.state.byInput.set("input", [testCase.input]);
        await super.measure(testCase);
        const seen = [this.state.answers, this.state.byInput.get("input")];
        this.score = seen.every((s) => s?.join() === testCase.input) ? 1 : 0;
        this.isSuccessful();
        return this.score;
      }
    }
    const { testResults } = await evaluate(cases(5), [new StatefulMetric()], {
      displayConfig: QUIET,
      cacheConfig: NO_CACHE,
    });
    expect(peak).toBeGreaterThan(1);
    expect(testResults.every((result) => result.success)).toBe(true);
  });

  test("state in an unknown class keeps a metric from being copied", () => {
    class Counter {
      count = 0;
    }
    const metric = Object.assign(new EchoMetric(), { nested: [new Counter()] });
    expect(canCopyMetric(metric)).toBe(false);
    const looped = Object.assign(new EchoMetric(), { self: {} as object });
    looped.self = { metric: looped };
    expect(canCopyMetric(looped)).toBe(true);
    expect(copyMetric(looped)).not.toBe(looped);
  });

  test("throttleValue spaces out the starts", async () => {
    const starts: number[] = [];
    await mapWithConcurrency(
      [1, 2, 3],
      3,
      async () => void starts.push(Date.now()),
      40,
    );
    expect(starts[1] - starts[0]).toBeGreaterThanOrEqual(35);
    expect(starts[2] - starts[1]).toBeGreaterThanOrEqual(35);
  });

  test("a failure stops new test cases from starting", async () => {
    const started: number[] = [];
    await expect(
      mapWithConcurrency([0, 1, 2, 3, 4], 2, async (item) => {
        started.push(item);
        if (item === 0) throw new Error("no");
        await wait(5);
      }),
    ).rejects.toThrow("no");
    await wait(20);
    expect(started).toEqual([0, 1]);
  });

  test.each([{ maxConcurrent: 0 }, { throttleValue: -1 }])(
    "%j is rejected",
    async (asyncConfig) => {
      await expect(
        evaluate(cases(1), [new EchoMetric()], { asyncConfig }),
      ).rejects.toThrow("must be at least");
      expect(peak).toBe(0);
    },
  );
});

describe("displayConfig", () => {
  const run = (displayConfig: object) =>
    evaluate(
      [...cases(1), new LLMTestCase({ input: "wrong", actualOutput: "<b>" })],
      [new EchoMetric()],
      {
        displayConfig: { ...QUIET, ...displayConfig },
        cacheConfig: NO_CACHE,
        identifier: "my/run",
      },
    );

  test("resultsFolder and resultsSubfolder save every run", async () => {
    await run({ resultsFolder: "out", resultsSubfolder: "sub" });
    await run({ resultsFolder: "out", resultsSubfolder: "sub" });
    const files = fs.readdirSync(path.join("out", "sub"));
    expect(files).toHaveLength(2);
    const saved = JSON.parse(
      fs.readFileSync(path.join("out", "sub", files[0]), "utf-8"),
    );
    expect(saved).toMatchObject({ testPassed: 1, testFailed: 1 });
  });

  test("the latest run is saved for `deepeval view` and `inspect`", async () => {
    await run({});
    expect(fs.existsSync(".deepeval/.latest_test_run.json")).toBe(true);
  });

  test("displayOption filters what's printed, not what's returned", async () => {
    const { testResults } = await run({
      printResults: true,
      displayOption: TestRunResultDisplay.FAILING,
    });
    const printed = (console.log as jest.Mock).mock.calls.flat().join("\n");
    expect(printed).toContain("test_case_1");
    expect(printed).not.toContain("test_case_0");
    expect(testResults).toHaveLength(2);
  });

  test("the HTML report escapes what the agent said", async () => {
    await run({ fileOutputDir: "reports", fileType: "html" });
    const [file] = fs.readdirSync("reports");
    expect(file).toMatch(/^my_run_.*\.html$/);
    const html = fs.readFileSync(path.join("reports", file), "utf-8");
    expect(html).toContain("&#60;b&#62;");
    expect(html).not.toContain("<b>");
  });

  test("a report without a file type fails before evaluating", async () => {
    await expect(run({ fileOutputDir: "reports" })).rejects.toThrow("fileType");
    expect(peak).toBe(0);
  });
});

describe("dataset.evaluate()", () => {
  const goldens = () =>
    Array.from({ length: 4 }, (_, i) => new Golden({ input: `${i}` }));
  let agentsRunning = 0;
  let agentsPeak = 0;

  const answer = observe({
    fn: async (question: string) => {
      // The first is the slowest, so they finish out of order.
      await wait(question === "0" ? 40 : 5);
      updateCurrentTrace({ input: question, output: `${question}!` });
      return `${question}!`;
    },
  });
  const agent = async (question: string) => {
    agentsPeak = Math.max(agentsPeak, ++agentsRunning);
    await wait(1);
    try {
      return await answer(question);
    } finally {
      agentsRunning--;
    }
  };

  beforeEach(() => {
    agentsRunning = agentsPeak = 0;
  });

  const loop = async (
    options: object,
    body: (dataset: EvaluationDataset, golden: Golden) => unknown,
  ) => {
    const dataset = new EvaluationDataset({ goldens: goldens() });
    for await (const golden of dataset.evalsIterator({
      metrics: [new EchoMetric()],
      displayConfig: QUIET,
      cacheConfig: NO_CACHE,
      ...options,
    }))
      await body(dataset, golden as Golden);
    return dataset;
  };

  test("runs overlap, and each is judged against its own golden", async () => {
    const dataset = await loop(
      { asyncConfig: { maxConcurrent: 2 } },
      (d, golden) => d.evaluate(agent(golden.input)),
    );
    expect(agentsPeak).toBe(2);
    expect(dataset.evalResults).toHaveLength(4);
    dataset.evalResults.forEach((result, i) => {
      expect(result).toMatchObject({ input: `${i}`, actualOutput: `${i}!` });
      expect(result.success).toBe(true);
    });
  });

  test("awaiting the agent still works", async () => {
    const dataset = await loop({}, (_d, golden) => agent(golden.input));
    expect(agentsPeak).toBe(1);
    expect(dataset.evalResults.map((r) => r.actualOutput)).toEqual([
      "0!",
      "1!",
      "2!",
      "3!",
    ]);
  });

  test("a failing agent fails its own golden, and no other", async () => {
    const broken = observe({
      fn: async (_question: string) => {
        throw new Error("agent down");
      },
    });
    const dataset = await loop({}, (d, golden) =>
      d.evaluate(
        golden.input === "1" ? broken(golden.input) : agent(golden.input),
      ),
    );
    // It isn't judged on an answer it never gave.
    expect(dataset.evalResults.map((result) => result.success)).toEqual([
      true,
      false,
      true,
      true,
    ]);
    expect(dataset.evalResults[1].metricsData).toEqual([]);
  });

  test("an agent that fails before it's traced still counts", async () => {
    const dataset = await loop({}, (d, golden) =>
      d.evaluate(
        golden.input === "1"
          ? Promise.reject(new Error("no connection"))
          : agent(golden.input),
      ),
    );
    expect(
      dataset.evalResults.map(({ input, success }) => [input, success]),
    ).toEqual([
      ["0", true],
      ["1", false],
      ["2", true],
      ["3", true],
    ]);
  });

  test("leaving the loop waits for traces that arrive late", async () => {
    let wasEvaluating = false;
    const removeHook = traceManager.addSettleHook(async () => {
      await wait(5);
      wasEvaluating = traceManager.isEvaluating;
    });
    try {
      await expect(
        loop({}, async (_d, golden) => {
          await agent(golden.input);
          throw new Error("loop body");
        }),
      ).rejects.toThrow("loop body");
    } finally {
      removeHook();
    }
    expect(wasEvaluating).toBe(true);
  });

  test("leaving the loop waits for the agents still running", async () => {
    let finished = 0;
    const slow = async () => {
      await wait(20);
      finished++;
    };
    const dataset = new EvaluationDataset({ goldens: goldens() });
    for await (const golden of dataset.evalsIterator({
      displayConfig: QUIET,
    })) {
      dataset.evaluate(slow());
      if (golden.input === "1") break;
    }
    expect(finished).toBe(2);

    await expect(
      loop({}, (d, golden) => {
        d.evaluate(slow());
        if (golden.input === "1") throw new Error("loop body");
      }),
    ).rejects.toThrow("loop body");
    expect(finished).toBe(4);
  });

  test("it throws outside of a loop", () => {
    expect(() => new EvaluationDataset().evaluate(Promise.resolve())).toThrow(
      "evalsIterator",
    );
  });
});
