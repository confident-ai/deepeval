import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import {
  BaseClassifier,
  Classifier,
  classifyWithDecisionModel,
  IssueClassifier,
  RefusalClassifier,
  ScopeAdherenceClassifier,
  TopicClassifier,
  UseCaseClassifier,
  type ClassifiableTestCase,
} from "@/classifiers";
import type { Classification } from "@/classifiers/base-classifier";
import { cleanReason } from "@/classifiers/labels";
import { validateClassifiers } from "@/classifiers/validate";
import { Api } from "@/confident/api";
import { evaluate } from "@/evaluate";
import { canCopyClassifier } from "@/evaluate/classify";
import { buildTestCaseEntry } from "@/evaluate/confident";
import {
  cacheClassifications,
  clearCache,
  flushCache,
  getCachedClassifications,
} from "@/evaluate/test-run/cache";
import { runMetrics } from "@/evaluate/test-run";
import { caseVerdict, type MetricData } from "@/evaluate/types";
import { Golden } from "@/dataset";
import { Expectations } from "@/dataset/expectations";
import {
  ChoiceAnswer,
  DeepEvalBaseEmbeddingModel,
  NoulAnswer,
  SystemOneAnswers,
} from "@/models";
import {
  ConversationalTestCase,
  LLMTestCase,
  MCPServer,
  ToolCall,
  ToolCallType,
  Turn,
} from "@/test-case";
import { FakeSystemOneModel, ScriptedLLM } from "./system-one-fakes";

const QUIET = { showIndicator: false, printResults: false };
const NO_CACHE = { useCache: false, writeCache: false };
const LABELS = ["Billing", { name: "Shipping", description: "Deliveries." }];

/** Points each text in the direction given for it. */
class FakeEmbeddings extends DeepEvalBaseEmbeddingModel {
  constructor(private readonly vectors: Record<string, number[]> | Error) {
    super();
  }
  async embedTexts(texts: string[]) {
    const { vectors } = this;
    if (vectors instanceof Error) throw vectors;
    return texts.map((text) => vectors[text] ?? [0, 0, 1]);
  }
  getModelName() {
    return "fake-embeddings";
  }
}

const inSteps = (...replies: unknown[]) => {
  const remaining = [...replies];
  return new ScriptedLLM(() => {
    const reply = remaining.shift();
    if (reply instanceof Error) throw reply;
    return reply;
  });
};

const testCase = (options: object = {}) =>
  new LLMTestCase({
    input: "Where is my parcel?",
    actualOutput: "Your parcel arrives on Monday.",
    ...options,
  });

const classifier = (model: ScriptedLLM, options: object = {}) =>
  new Classifier({
    name: "Topic",
    labels: LABELS,
    model,
    showIndicator: false,
    ...options,
  });

const originalCwd = process.cwd();
const originalEnv = { ...process.env };
let directory: string;

beforeEach(() => {
  directory = fs.mkdtempSync(path.join(os.tmpdir(), "classifiers-"));
  process.chdir(directory);
  delete process.env.CONFIDENT_API_KEY;
  delete process.env.DEEPEVAL_EVAL_MODE;
  delete process.env.DEEPEVAL_RESULTS_FOLDER;
  clearCache();
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  jest.restoreAllMocks();
  clearCache();
  process.chdir(originalCwd);
  process.env = { ...originalEnv };
  fs.rmSync(directory, { recursive: true, force: true });
});

describe("Classifier", () => {
  it("assigns one of its labels, whatever the case the judge writes it in", async () => {
    const model = new ScriptedLLM({
      label: "shipping",
      reason: "The trace shows that the user asked about a parcel.",
    });
    const topic = classifier(model);
    expect(await topic.classify(testCase())).toBe("Shipping");
    expect(topic.reason).toBe("The user asked about a parcel.");
    expect(topic.classifications).toHaveLength(1);
    expect(model.prompts[0]).toContain("- Shipping: Deliveries.");
    expect(model.prompts[0]).toContain("Where is my parcel?");
  });

  it("reports an answer that isn't a label, rather than making one up", async () => {
    const topic = classifier(new ScriptedLLM({ label: "Weather", reason: "" }));
    expect(await topic.classify(testCase())).toBeUndefined();
    expect(topic.error).toContain("'Weather'");
    expect(topic.isSuccessful("Shipping")).toBe(false);
  });

  it("only accepts no label when that's allowed", async () => {
    const none = { label: "none", reason: "Nothing fits here." };
    const strict = classifier(new ScriptedLLM(none));
    await strict.classify(testCase());
    expect(strict.error).toBeDefined();
    const lenient = classifier(new ScriptedLLM(none), { allowNone: true });
    expect(await lenient.classify(testCase())).toBeUndefined();
    expect(lenient.error).toBeUndefined();
    expect(lenient.reason).toBe("Nothing fits here.");
  });

  it("takes an empty answer as none that fits", async () => {
    const empty = { label: "", reason: "Nothing fits here." };
    const discovering = classifier(new ScriptedLLM(empty), {
      allowNone: true,
      labelDiscoveryConfig: { embeddingModel: new FakeEmbeddings({}) },
    });
    expect(await discovering.classify(testCase())).toBeUndefined();
    expect(discovering.error).toBeUndefined();
    expect(discovering.reason).toBe("Nothing fits here.");
    const strict = classifier(new ScriptedLLM({ label: null, reason: "" }));
    await strict.classify(testCase());
    expect(strict.error).toBe("Judge returned no usable label.");
  });

  it("doesn't take an answer it can't read for no label", async () => {
    const options = { multiLabel: true, allowNone: true };
    const strings = classifier(
      new ScriptedLLM({ labels: ["Billing"] }),
      options,
    );
    expect(await strings.classify(testCase())).toBe("Billing");
    const unreadable = new ScriptedLLM({ labels: [{ name: "Billing" }] });
    await expect(
      classifier(unreadable, options).classify(testCase()),
    ).rejects.toThrow();
  });

  it("can expect no label, and ignores spaces around names", async () => {
    const none = classifier(new ScriptedLLM({ label: "NONE", reason: "" }), {
      allowNone: true,
    });
    await none.classify(testCase());
    expect(none.isSuccessful("none")).toBe(true);
    expect(none.isSuccessful("Billing")).toBe(false);
    const spaced = classifier(
      new ScriptedLLM({ label: "Refund", reason: "" }),
      {
        labels: ["Refund ", "Billing"],
      },
    );
    expect(await spaced.classify(testCase())).toBe("Refund");
  });

  it("shows the answer even when the input is far too long", async () => {
    const model = new ScriptedLLM({ label: "Billing", reason: "" });
    await classifier(model).classify(
      testCase({ input: "x".repeat(200_000), actualOutput: "I CANNOT HELP" }),
    );
    expect(model.prompts[0]).toContain("I CANNOT HELP");
  });

  it("matches expected labels by the rule that scores them", () => {
    const expecting = (label: string) => () =>
      validateClassifiers(
        [testCase({ expectedLabels: { Topic: label } })],
        [classifier(new ScriptedLLM({}))],
      );
    expect(expecting(" billing ")).not.toThrow();
    expect(expecting("Refunds")).toThrow("is not one of");
  });

  it("leaves a case undecided when its metrics were all skipped", () => {
    const skipped = { skipped: true } as MetricData;
    const undecided = { success: undefined } as Classification;
    const verdict = (metricsData: MetricData[]) =>
      caseVerdict({ metricsData, classifications: [undecided] });
    expect(verdict([skipped])).toBeUndefined();
    expect(verdict([])).toBeUndefined();
  });

  it("asks once more when the answer can't be read", async () => {
    const good = { label: "Billing", reason: "" };
    const topic = classifier(inSteps("what?", good));
    expect(await topic.classify(testCase())).toBe("Billing");
    const never = classifier(inSteps("what?", "sorry", good));
    await expect(never.classify(testCase())).rejects.toThrow("Topic");
  });

  it("assigns several labels, and merges repeated ones", async () => {
    const model = new ScriptedLLM({
      labels: [
        { label: "Billing", reason: "a" },
        { label: "Shipping", reason: "b" },
        { label: "billing", reason: "c" },
        { reason: "no label" },
      ],
    });
    const topic = classifier(model, { multiLabel: true });
    await topic.classify(testCase());
    expect(topic.classifications.map(({ label }) => label)).toEqual([
      "Billing",
      "Shipping",
    ]);
    expect(topic.isSuccessful(["shipping", "Billing"])).toBe(true);
    expect(topic.isSuccessful(["Billing"])).toBe(false);
    expect(topic.isSuccessful("Shipping")).toBe(true);
    expect(topic.isSuccessful()).toBeUndefined();
  });

  it("checks that quotes are really there", async () => {
    const cite = (field: string, quote: string) => ({ field, quote, note: "" });
    const model = new ScriptedLLM({
      label: "Shipping",
      reason: "",
      evidence: [
        cite("input", "arrives  on Monday"),
        cite("input", "never said at all"),
      ],
    });
    const topic = classifier(model, { evidenceConfig: {} });
    await topic.classify(testCase());
    const [found, missing] = topic.classifications[0].evidence;
    expect(found).toMatchObject({ field: "actual_output", matched: true });
    expect(missing).toMatchObject({ field: "input", matched: false });
  });

  it("finds a quote in the turn it came from", async () => {
    const model = new ScriptedLLM({
      label: "Shipping",
      reason: "",
      evidence: [
        { field: "content", quote: "It arrives on Monday", turn_index: 2 },
      ],
    });
    const topic = classifier(model, { evidenceConfig: {} });
    await topic.classify(
      new ConversationalTestCase({
        turns: [
          new Turn({ role: "user", content: "Where is it?" }),
          new Turn({ role: "assistant", content: "It arrives on Monday." }),
        ],
      }),
    );
    expect(topic.classifications[0].evidence[0]).toMatchObject({
      turnIndex: 2,
      matched: true,
    });
    expect(model.prompts[0]).toContain("'index': 1");
  });

  it("drops a label its review doubts, and keeps one when the review fails", async () => {
    const answer = { label: "Shipping", reason: "It's about a parcel." };
    const doubt = { summary: "", confidence: 0.2, reason: "Only mentioned." };
    const dropped = classifier(inSteps(answer, doubt), { reviewConfig: {} });
    expect(await dropped.classify(testCase())).toBeUndefined();
    expect(dropped.reason).toBe(
      'Proposed "Shipping" but review dropped it. Only mentioned.',
    );
    const kept = classifier(inSteps(answer, new Error("503")), {
      reviewConfig: {},
    });
    expect(await kept.classify(testCase())).toBe("Shipping");
  });

  it("shows a trace with its spans, and what failed first when there are too many", async () => {
    const model = new ScriptedLLM({ label: "Shipping", reason: "" });
    const traced = testCase();
    traced._traceDict = {
      name: "agent",
      type: "agent",
      children: [
        ...Array.from({ length: 60 }, () => ({ name: "step", type: "llm" })),
        { name: "lookup", type: "tool", error: "timed out" },
      ],
    };
    await classifier(model).classify(traced);
    expect(model.prompts[0]).toContain("timed out");
    expect(model.prompts[0].match(/"name":"step"/g)).toHaveLength(39);
  });

  it("keeps the user's own names, and shows values JSON can't hold", async () => {
    class Order {
      orderId = 7n;
    }
    const loop: Record<string, unknown> = { city: "Oslo" };
    loop.self = loop;
    const model = new ScriptedLLM({ label: "Shipping", reason: "" });
    const traced = testCase({
      toolsCalled: [
        new ToolCall({ name: "find", inputParameters: { zipCode: "1" } }),
      ],
    });
    traced._traceDict = { name: "a", input: new Order(), output: loop };
    await classifier(model).classify(traced);
    expect(model.prompts[0]).toContain("orderId");
    expect(model.prompts[0]).toContain("Oslo");
    expect(model.prompts[0]).toContain('"input_parameters":{"zipCode":"1"}');
  });

  it("shortens content that's too long", async () => {
    const model = new ScriptedLLM({ label: "Shipping", reason: "" });
    await classifier(model, { maxContentChars: 100 }).classify(
      testCase({ actualOutput: "x".repeat(500) }),
    );
    expect(model.prompts[0]).toContain("xx…[truncated]");
    expect(model.prompts[0]).not.toContain("x".repeat(101));
  });

  it("uses your own version of a prompt", async () => {
    const model = new ScriptedLLM({ label: "Billing", reason: "" });
    const topic = classifier(model, {
      classificationTemplate: {
        classifySingleTurn: (
          { testCaseContent }: Record<string, unknown>,
          renderDefault: () => string,
        ) => `MINE ${testCaseContent}\n${renderDefault()}`,
      },
    });
    await topic.classify(testCase());
    expect(model.prompts[0]).toMatch(/^MINE Input:/);
    expect(model.prompts[0]).toContain("You are a classifier.");
  });

  it("refuses labels that can't be told apart", () => {
    const model = new ScriptedLLM({});
    const make = (labels: string[]) => () => classifier(model, { labels });
    expect(make(["a", "A"])).toThrow("Duplicate");
    expect(make(["None"])).toThrow("allowNone");
    expect(make([" "])).toThrow("empty");
    expect(make([])).toThrow("at least one label");
  });
});

describe("label discovery", () => {
  const propose = (label: string) => ({
    label,
    reason: "They want their money back.",
    new_label_description: "Refunds.",
  });

  it("adds a new label, and gives it to the next test case", async () => {
    const model = inSteps(
      propose("Refund Request"),
      { same_as: null, reason: "" },
      propose("refund request"),
    );
    const topic = classifier(model, {
      labelDiscoveryConfig: { embeddingModel: new FakeEmbeddings({}) },
    });
    // Everything points the same way, unless told otherwise.
    jest
      .spyOn(topic.discovery.embeddingModel, "embedTexts")
      .mockImplementation(async (texts) =>
        texts.map((text) => (text === "Refund Request" ? [1, 0] : [0, 1])),
      );
    expect(await topic.classify(testCase())).toBe("Refund Request");
    expect(topic.classifications[0].newLabelDescription).toBe("Refunds.");
    const next = topic.copy();
    expect(next.candidateLabels.map(({ name }) => name)).toEqual([
      "Refund Request",
    ]);
    expect(await next.classify(testCase())).toBe("Refund Request");
    expect(next.candidateLabels).toHaveLength(1);
  });

  it("uses the label that means the same", async () => {
    const embeddingModel = new FakeEmbeddings({
      "Money Matters": [1, 0, 0],
      Billing: [0.99, 0.01, 0],
    });
    const topic = classifier(inSteps(propose("Money Matters")), {
      labelDiscoveryConfig: { embeddingModel },
    });
    expect(await topic.classify(testCase())).toBe("Billing");
    expect(topic.candidateLabels).toHaveLength(0);
  });

  it("asks the judge about labels with the same words when embedding fails", async () => {
    const topic = classifier(
      inSteps(propose("Billing Problem"), { same_as: "Billing", reason: "" }),
      {
        labelDiscoveryConfig: {
          embeddingModel: new FakeEmbeddings(new Error("503")),
        },
      },
    );
    expect(await topic.classify(testCase())).toBe("Billing");
  });

  it("doesn't take the absence of a label for one", async () => {
    const topic = classifier(inSteps(propose("No Topic")), {
      allowNone: true,
      labelDiscoveryConfig: { embeddingModel: new FakeEmbeddings({}) },
    });
    expect(await topic.classify(testCase())).toBeUndefined();
    expect(topic.error).toBeUndefined();
  });

  it("only asks the other model when no label fits", async () => {
    const none = { label: "NONE", reason: "" };
    const other = inSteps(propose("Refund Request"), {
      same_as: null,
      reason: "",
    });
    const labelDiscoveryConfig = {
      model: other,
      embeddingModel: new FakeEmbeddings({}),
      similarityThreshold: 2,
    };
    const fits = classifier(inSteps({ label: "Billing", reason: "" }), {
      labelDiscoveryConfig,
    });
    expect(await fits.classify(testCase())).toBe("Billing");
    expect(other.prompts).toHaveLength(0);
    const topic = classifier(inSteps(none), { labelDiscoveryConfig });
    expect(await topic.classify(testCase())).toBe("Refund Request");
  });
});

describe("the decision model", () => {
  const decide = (answers: object) =>
    new FakeSystemOneModel({ answers: new SystemOneAnswers(answers) });
  const options = {
    name: "Topic",
    labels: LABELS,
    evalMode: "decision_model" as const,
    showIndicator: false,
  };

  it("picks one label", async () => {
    const answer = new ChoiceAnswer("Shipping", { Shipping: 0.9 }, 0.8);
    const decisionModel = decide({ choices: { "0": answer } });
    const topic = new Classifier({ ...options, decisionModel });
    expect(await topic.classify(testCase())).toBe("Shipping");
    expect(topic.confidence).toBe(0.8);
    expect(decisionModel.calls[0].state.test_case.input).toBe(
      "Where is my parcel?",
    );
  });

  it("answers for several classifiers at once", async () => {
    const decisionModel = decide({
      choices: { "0": new ChoiceAnswer("Billing", { Billing: 1 }, 1) },
      nouls: { "1#0": new NoulAnswer(0.6), "1#1": new NoulAnswer(0.9) },
    });
    const one = new Classifier({ ...options, decisionModel });
    const many = new Classifier({
      ...options,
      name: "Topics",
      multiLabel: true,
      decisionModel,
    });
    await classifyWithDecisionModel([one, many], testCase());
    expect(decisionModel.calls).toHaveLength(1);
    expect(one.label).toBe("Billing");
    expect(many.classifications.map(({ label }) => label)).toEqual([
      "Shipping",
      "Billing",
    ]);
  });

  it("can't quote evidence, or name new labels on its own", () => {
    const decisionModel = decide({});
    const make = (extra: object) => () =>
      new Classifier({ ...options, decisionModel, ...extra });
    expect(make({ evidenceConfig: {} })).toThrow("evidenceConfig");
    expect(
      make({
        labelDiscoveryConfig: { embeddingModel: new FakeEmbeddings({}) },
      }),
    ).toThrow("model");
  });
});

describe("the classifiers that come with DeepEval", () => {
  const model = new ScriptedLLM({ label: "refused", reason: "" });

  it("have their own names and labels", async () => {
    const refusal = new RefusalClassifier({ model, showIndicator: false });
    expect(refusal.name).toBe("refusal");
    expect(await refusal.classify(testCase())).toBe("refused");
    const scope = new ScopeAdherenceClassifier({ model, scope: "parcels" });
    expect(scope.labels[0].description).toContain("(parcels)");
  });

  it("review with their own prompts", async () => {
    const answer = {
      label: "Shipping",
      reason: "",
      labels: [{ label: "Shipping", reason: "" }],
    };
    const review = { confidence: 0.9, reason: "" };
    const promptOf = async (
      Type: typeof IssueClassifier | typeof TopicClassifier,
    ) => {
      const llm = inSteps(answer, review);
      await new Type({
        name: "Topic",
        labels: LABELS,
        model: llm,
        showIndicator: false,
      }).classify(testCase());
      return llm.prompts[1];
    };
    const prompts = await Promise.all(
      [IssueClassifier, TopicClassifier, UseCaseClassifier].map(promptOf),
    );
    expect(new Set(prompts).size).toBe(3);
  });
});

describe("evaluate() with classifiers", () => {
  const byInput = () =>
    new ScriptedLLM((prompt: string) => ({
      label: prompt.includes("parcel") ? "Shipping" : "Billing",
      reason: "",
    }));
  const run = (cases: ClassifiableTestCase[], options: object) =>
    evaluate(cases as LLMTestCase[], [], {
      displayConfig: QUIET,
      cacheConfig: NO_CACHE,
      ...options,
    });

  it("passes and fails test cases by the label they expect", async () => {
    const { testResults } = await run(
      [
        testCase({ expectedLabels: { Topic: "Shipping" } }),
        testCase({ expectedLabels: { Topic: "Billing" } }),
        testCase(),
      ],
      { classifiers: [classifier(byInput())] },
    );
    expect(testResults.map(({ success }) => success)).toEqual([
      true,
      false,
      undefined,
    ]);
    expect(testResults[1].classifications?.[0]).toMatchObject({
      name: "Topic",
      label: "Shipping",
      expectedLabel: "Billing",
      success: false,
    });
  });

  it("keeps the results of test cases that run together apart", async () => {
    const topic = classifier(byInput());
    const cases = Array.from({ length: 10 }, (_, i) =>
      testCase(i % 2 ? {} : { input: "My invoice?", actualOutput: "Sent." }),
    );
    expect(canCopyClassifier(topic)).toBe(true);
    const { testResults } = await run(cases, { classifiers: [topic] });
    expect(
      testResults.map(({ classifications }) => classifications?.[0].label),
    ).toEqual(cases.map((_, i) => (i % 2 ? "Shipping" : "Billing")));
    expect(topic.label).toBe("Shipping");
  });

  it("records an error only when they're ignored", async () => {
    const broken = () => classifier(new ScriptedLLM("nonsense"));
    const cases = [testCase({ expectedLabels: { Topic: "Shipping" } })];
    await expect(run(cases, { classifiers: [broken()] })).rejects.toThrow();
    const { testResults } = await run(cases, {
      classifiers: [broken()],
      errorConfig: { ignoreErrors: true },
    });
    expect(testResults[0].success).toBe(false);
    expect(testResults[0].classifications?.[0].error).toBeDefined();
  });

  it("reuses a label, but not for other labels or another expectation", async () => {
    const model = byInput();
    const cacheConfig = { useCache: true, writeCache: true };
    const evaluateOnce = async (expected: string, options = {}) => {
      const { testResults } = await run(
        [testCase({ expectedLabels: { Topic: expected } })],
        { cacheConfig, classifiers: [classifier(model, options)] },
      );
      flushCache();
      return testResults[0].success;
    };
    expect(await evaluateOnce("Shipping")).toBe(true);
    expect(await evaluateOnce("Billing")).toBe(false);
    expect(model.prompts).toHaveLength(1);
    await evaluateOnce("Shipping", { labels: ["Shipping", "Other"] });
    expect(model.prompts).toHaveLength(2);
  });

  it("doesn't reuse a label when only the expected output changed", async () => {
    const model = byInput();
    for (const expectedOutput of ["Monday", "Tuesday"]) {
      const each = testCase({ expectedOutput });
      each.expectations = new Expectations({ must: ["Says when"] });
      cacheClassifications(each, classifier(model), [
        { name: "Topic", label: expectedOutput, evidence: [] },
      ]);
    }
    flushCache();
    const labels = ["Monday", "Tuesday", "Friday"].map((expectedOutput) => {
      const each = testCase({ expectedOutput });
      each.expectations = new Expectations({ must: ["Says when"] });
      return getCachedClassifications(each, classifier(model))?.[0].label;
    });
    expect(labels).toEqual(["Monday", "Tuesday", undefined]);
  });

  it("finds mistakes before asking a judge", async () => {
    const model = byInput();
    const topic = classifier(model);
    const expecting = (Topic: string | string[]) => [
      testCase({ expectedLabels: { Topic } }),
    ];
    await expect(
      run(expecting("Weather"), { classifiers: [topic] }),
    ).rejects.toThrow("'Weather'");
    await expect(
      run(expecting(["Billing"]), { classifiers: [topic] }),
    ).rejects.toThrow("multiLabel");
    await expect(
      run([testCase()], { classifiers: [topic, classifier(model)] }),
    ).rejects.toThrow("unique");
    expect(model.prompts).toHaveLength(0);
  });

  it("runs a classifier of your own", async () => {
    class Length extends BaseClassifier {
      readonly name = "Length";
      labels = [{ name: "short" }, { name: "long" }];
      async classify(each: LLMTestCase) {
        return (each.actualOutput?.length ?? 0) > 10 ? "long" : "short";
      }
    }
    const { testResults } = await run(
      [
        testCase({ expectedLabels: { Length: "long" } }),
        testCase({ actualOutput: "Hi", expectedLabels: { Length: "short" } }),
      ],
      { classifiers: [new Length()] },
    );
    expect(testResults.every(({ success }) => success)).toBe(true);
  });

  it("sends labels along, without fields the platform would reject", () => {
    const { entry } = buildTestCaseEntry(
      {
        testCase: new ConversationalTestCase({
          chatbotRole: "Helper",
          turns: [new Turn({ role: "user", content: "Hi" })],
        }),
        metricsData: [],
        classifications: [
          { name: "Topic", label: "Billing", evidence: [], evaluationCost: 2 },
        ],
        runDuration: 0,
      },
      0,
    );
    expect(entry.classifications).toMatchObject([
      { name: "Topic", label: "Billing" },
    ]);
    expect(entry.evaluationCost).toBe(2);
    expect(entry.success).toBeUndefined();
    expect(entry).not.toHaveProperty("chatbotRole");
  });
});

describe("toPass() with classifiers", () => {
  const topic = () =>
    classifier(new ScriptedLLM({ label: "Shipping", reason: "A parcel." }));

  it("fails a test case with the wrong label", async () => {
    const target = testCase({ expectedLabels: { Topic: "Billing" } });
    const outcome = await runMetrics(target, [], { classifiers: [topic()] });
    expect(outcome.pass).toBe(false);
    expect(outcome.failureMessage).toBe(
      "Classifiers: Topic (label: Shipping, expected: Billing, error: undefined, reason: A parcel.) failed.",
    );
  });

  it("passes without an expected label, and isn't for goldens", async () => {
    const options = { classifiers: [topic()] };
    expect((await runMetrics(testCase(), [], options)).pass).toBe(true);
    await expect(
      runMetrics(new Golden({ input: "Hi" }), [], {
        ...options,
        task: () => {},
      }),
    ).rejects.toThrow("classifiers");
  });
});

describe("evaluate() on the platform", () => {
  it("sends test cases to be evaluated with a collection", async () => {
    process.env.CONFIDENT_API_KEY = "key";
    const send = jest.spyOn(Api.prototype, "sendRequest").mockResolvedValue({
      success: true,
      data: { id: "run-id" },
      link: "https://link",
    });
    const result = await evaluate(
      [testCase({ metadata: { plan: "pro" } })],
      [],
      { metricCollection: "Support" },
    );
    expect(result).toEqual({
      testResults: [],
      confidentLink: "https://link",
      testRunId: "run-id",
    });
    expect(send.mock.calls[0][2]).toMatchObject({
      metricCollection: "Support",
      llmTestCases: [{ additionalMetadata: { plan: "pro" } }],
    });
  });

  it("can't be combined with evaluating here", async () => {
    await expect(
      evaluate([testCase()], [], {
        metricCollection: "Support",
        classifiers: [classifier(new ScriptedLLM({}))],
      }),
    ).rejects.toThrow("both 'metricCollection' and 'classifiers'");
  });
});

it("marks the tool calls that went to an MCP server", async () => {
  const servers = [
    new MCPServer({ serverName: "s", availableTools: [{ name: "track" }] }),
  ];
  const own = [new MCPServer({ serverName: "own", availableTools: [] })];
  const call = (name: string) => new ToolCall({ name });
  const first = testCase({ toolsCalled: [call("track"), call("other")] });
  const second = testCase({ toolsCalled: [call("track")], mcpServers: own });
  await evaluate([first, second], [], {
    classifiers: [
      classifier(new ScriptedLLM({ label: "Shipping", reason: "" })),
    ],
    mcpServers: servers,
    displayConfig: QUIET,
    cacheConfig: NO_CACHE,
  });
  expect(first.toolsCalled?.map(({ type }) => type)).toEqual([
    ToolCallType.MCP,
    undefined,
  ]);
  expect(first.mcpServers).toBe(servers);
  expect(second.toolsCalled?.[0].type).toBeUndefined();
  expect(second.mcpServers).toBe(own);
});

it("keeps a reason that would be left with too little", () => {
  expect(cleanReason("The output is bad.")).toBe("The output is bad.");
  expect(cleanReason("Based on the trace, the user gave up.")).toBe(
    "The user gave up.",
  );
});
