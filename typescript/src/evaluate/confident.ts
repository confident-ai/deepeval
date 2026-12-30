import { Api, Endpoints, HttpMethods } from "@/confident/api";
import {
  ConversationalTestCase,
  type LLMTestCase,
  ToolCall,
  Turn,
  resolveRetrievalContext,
} from "@/test-case";
import { envNumber } from "@/env-flags";
import { DeepEvalError } from "@/errors";
import type { Classification } from "@/classifiers/base-classifier";
import { defaultTestRunIdentifier } from "@/evaluate/test-run/identifier";
import type { SimulationStream } from "@/evaluate/test-run/stream";
import { toApiImages } from "@/test-case/mllm-image";
import {
  MetricData,
  ApiToolCall,
  ApiToolCallSchema,
  ApiMetricData,
  ApiMetricDataSchema,
  EvaluatedCase,
  ArenaCaseResult,
  ContestantRun,
  ApiClassificationSchema,
  caseVerdict,
  withoutExpectations,
} from "@/evaluate/types";
import {
  processHyperparameters,
  resolveHyperparameters,
  type ProcessedHyperparameters,
} from "@/evaluate/hyperparameters";

// --- shared leaf conversions (zod parse validates + strips extra fields) ---

export const convertTool = (t: ToolCall): ApiToolCall =>
  ApiToolCallSchema.parse(t);
const convertMetricData = (m: MetricData): ApiMetricData =>
  ApiMetricDataSchema.parse(m);

export function convertTurn(turn: Turn, order: number) {
  return {
    role: turn.role,
    content: turn.content,
    order,
    userId: turn.userId,
    retrievalContext: resolveRetrievalContext(turn.retrievalContext),
    toolsCalled: turn.toolsCalled?.map(convertTool),
    metadata: turn.metadata,
  };
}

function caseCost(results: { evaluationCost?: number }[]): number | undefined {
  const costs = results
    .map((m) => m.evaluationCost)
    .filter((c): c is number => c != null);
  return costs.length ? costs.reduce((s, c) => s + c, 0) : undefined;
}

/**
 * What a test case says, as opposed to how it was judged. Confident AI rejects a
 * test run with a field it doesn't know.
 */
export const conversationFields = (testCase: ConversationalTestCase) => ({
  name: testCase.name,
  turns: testCase.turns.map(convertTurn),
  scenario: testCase.scenario,
  expectedOutcome: testCase.expectedOutcome,
  expectedTools: testCase.expectedTools?.map(convertTool),
  userDescription: testCase.userDescription,
  context: testCase.context,
  metadata: testCase.metadata,
  comments: testCase.comments,
  tags: testCase.tags,
  imagesMapping: toApiImages(testCase.getImagesMapping()),
});

export const singleTurnFields = (testCase: LLMTestCase) => ({
  name: testCase.name,
  input: testCase.input,
  actualOutput: testCase.actualOutput,
  expectedOutput: testCase.expectedOutput,
  context: testCase.context,
  retrievalContext: resolveRetrievalContext(testCase.retrievalContext),
  toolsCalled: testCase.toolsCalled?.map(convertTool),
  expectedTools: testCase.expectedTools?.map(convertTool),
  tokenCost: testCase.tokenCost,
  inputTokenCount: testCase.inputTokenCount,
  outputTokenCount: testCase.outputTokenCount,
  completionTime: testCase.completionTime,
  metadata: testCase.metadata,
  comments: testCase.comments,
  tags: testCase.tags,
  imagesMapping: toApiImages(testCase.getImagesMapping()),
});

interface MetricScores {
  metric: string;
  scores: number[];
  passes: number;
  fails: number;
  errors: number;
}

type ScoredMetric = Pick<
  MetricData,
  "name" | "score" | "success" | "error" | "skipped"
>;

/** The scores of each metric, by its name. */
class ScoresByMetric {
  private readonly byName = new Map<string, MetricScores>();

  add({ name, score, success, error, skipped }: ScoredMetric): void {
    if (skipped) return;
    let entry = this.byName.get(name);
    if (!entry) {
      entry = { metric: name, scores: [], passes: 0, fails: 0, errors: 0 };
      this.byName.set(name, entry);
    }
    if (error) {
      entry.errors += 1;
      return;
    }
    if (score != null) entry.scores.push(score);
    // A score-only metric has no verdict, so it counts as neither.
    if (success === true) entry.passes += 1;
    else if (success === false) entry.fails += 1;
  }

  toList(): MetricScores[] {
    return [...this.byName.values()];
  }
}

/** What Confident AI calls each kind of span, and where a trace has them. */
const SPAN_KINDS = {
  agent: "agentSpans",
  tool: "toolSpans",
  retriever: "retrieverSpans",
  llm: "llmSpans",
  base: "baseSpans",
} as const;

type ScoredTrace = Partial<
  Record<
    (typeof SPAN_KINDS)[keyof typeof SPAN_KINDS],
    { name?: string; metricsData?: ScoredMetric[] }[]
  >
>;

/**
 * Every metric's scores, and those of components by the kind and name of their
 * span. A run without the second is taken as an end-to-end one.
 */
function buildMetricsScores(cases: PersistedCase[]) {
  const all = new ScoresByMetric();
  const byKind: Record<string, Record<string, ScoresByMetric>> = {};
  for (const { metricsData, entry } of cases) {
    withoutExpectations(metricsData).forEach((metric) => all.add(metric));
    const trace = entry.trace as ScoredTrace | undefined;
    for (const [kind, key] of Object.entries(SPAN_KINDS))
      for (const { name = "", metricsData = [] } of trace?.[key] ?? [])
        for (const metric of metricsData) {
          // Skipped, which isn't said in a trace.
          if (metric.score == null && !metric.error) continue;
          all.add(metric);
          const spans = (byKind[kind] ??= {});
          (spans[name] ??= new ScoresByMetric()).add(metric);
        }
  }
  const mapValues = <T, U>(record: Record<string, T>, map: (value: T) => U) =>
    Object.fromEntries(
      Object.entries(record).map(([key, value]) => [key, map(value)]),
    );
  const traceMetricsScores = Object.keys(byKind).length
    ? mapValues(
        { agent: {}, tool: {}, retriever: {}, llm: {}, base: {}, ...byKind },
        (spans) =>
          mapValues(spans as Record<string, ScoresByMetric>, (scores) =>
            Object.fromEntries(
              scores.toList().map((each) => [each.metric, each]),
            ),
          ),
      )
    : undefined;
  return { metricsScores: all.toList(), traceMetricsScores };
}

/** How many test cases go in one request, unless it's set in the environment. */
const CASES_PER_REQUEST = 40;
const CONVERSATIONS_PER_REQUEST = 20;

function inBatches<T>(items: T[], defaultSize: number): T[][] {
  const custom = envNumber("CONFIDENT_TEST_CASE_BATCH_SIZE") ?? 0;
  const size = Number.isInteger(custom) && custom > 0 ? custom : defaultSize;
  const batches: T[][] = [];
  for (let from = 0; from < items.length; from += size)
    batches.push(items.slice(from, from + size));
  return batches;
}

export interface PersistedCase {
  conversational: boolean;
  entry: Record<string, unknown>;
  metricsData: MetricData[];
  classifications?: Classification[];
  datasetAlias?: string;
  datasetId?: string;
  datasetVersion?: string;
  displayOnly?: boolean;
  /** Which conversation of a streamed run it is. */
  streamUuid?: string;
}

export function buildTestCaseEntry(
  evaluated: EvaluatedCase,
  order: number,
): PersistedCase {
  const { testCase, metricsData, classifications, runDuration, trace } =
    evaluated;
  const expectationsMetric = metricsData.find((m) => m.expectationsData);
  const results = {
    success: caseVerdict(evaluated),
    flaky: testCase.flaky,
    // It has no way to say that one was skipped.
    metricsData: withoutExpectations(metricsData)
      .filter(({ skipped }) => !skipped)
      .map(convertMetricData),
    classifications: classifications?.length
      ? classifications.map((each) => ApiClassificationSchema.parse(each))
      : undefined,
    expectationsData: expectationsMetric && {
      ...expectationsMetric.expectationsData,
      evaluationCost: expectationsMetric.evaluationCost,
    },
    runDuration,
    evaluationCost: caseCost([...metricsData, ...(classifications ?? [])]),
    order,
  };
  const name = testCase.name ?? evaluated.testName ?? `test_case_${order}`;
  const conversational = testCase instanceof ConversationalTestCase;
  return {
    conversational,
    metricsData,
    classifications,
    datasetAlias: testCase._datasetAlias,
    datasetId: testCase._datasetId,
    datasetVersion: testCase._datasetVersion,
    displayOnly: evaluated.displayOnly,
    streamUuid: conversational ? testCase._streamUuid : undefined,
    entry: conversational
      ? { ...conversationFields(testCase), name, ...results }
      : { ...singleTurnFields(testCase), name, ...results, trace },
  };
}

export interface PostTestRunOptions {
  official?: boolean;
  /** Suppress the "posted to Confident AI" line so the caller can print its own. */
  silent?: boolean;
  identifier?: string;
  /** What `deepeval test run` was given to run. */
  testFile?: string;
  hyperparameters?: ProcessedHyperparameters;
  /** The run its conversations were streamed to, to finish. */
  stream?: SimulationStream;
}

export interface PostedTestRun {
  link: string | null;
  testRunId: string | null;
  /** The multi-turn cases', when a run had both kinds. */
  otherTestRunId?: string;
}

/** Some of the run is on Confident AI already, so another upload repeats it. */
export class IncompleteUploadError extends DeepEvalError {}

async function sendTestRun(
  persisted: PersistedCase[],
  runDuration: number,
  options: PostTestRunOptions,
): Promise<PostedTestRun> {
  const { official, silent, identifier, testFile, hyperparameters, stream } =
    options;
  const apiKey = process.env.CONFIDENT_API_KEY;
  if (!apiKey || apiKey.trim() === "" || persisted.length === 0) {
    return { link: null, testRunId: null };
  }

  const testCases: Record<string, unknown>[] = [];
  const conversationalTestCases: Record<string, unknown>[] = [];
  let testPassed = 0;
  let testFailed = 0;
  let totalCost = 0;
  let hasCost = false;

  // Component results are reported locally only: on the platform they belong to
  // the turn's trace, not as test cases beside it. Their scores are read from it.
  const postable = persisted.filter((c) => !c.displayOnly);
  if (postable.length === 0) return { link: null, testRunId: null };

  postable.forEach(({ conversational, entry }, order) => {
    entry.order = order;
    if (entry.success) testPassed += 1;
    else if (entry.success === false) testFailed += 1;
    const cost = entry.evaluationCost as number | undefined;
    if (cost != null) {
      totalCost += cost;
      hasCost = true;
    }
    if (conversational) conversationalTestCases.push(entry);
    else testCases.push(entry);
  });

  const datasetAlias = postable.find((c) => c.datasetAlias)?.datasetAlias;
  // The version has to be of the dataset the id is for.
  const { datasetId, datasetVersion } = postable.find((c) => c.datasetId) ?? {};

  const summary = {
    ...buildMetricsScores(postable),
    testFile,
    testPassed,
    testFailed,
    runDuration,
    evaluationCost: hasCost ? totalCost : undefined,
    official: official || undefined,
    identifier:
      identifier ||
      stream?.name ||
      defaultTestRunIdentifier(new Date(Date.now() - runDuration * 1000)),
    datasetAlias: datasetAlias || undefined,
    datasetId: datasetId || undefined,
    datasetVersion: datasetVersion || undefined,
    hyperparameters:
      hyperparameters && Object.keys(hyperparameters).length
        ? hyperparameters
        : undefined,
  };

  const streamed = await stream?.complete(summary, postable);
  if (streamed) {
    if (streamed.link && !silent)
      console.log(`\n✅ Test run posted to Confident AI: ${streamed.link}`);
    return streamed;
  }
  await stream?.stop("cancelled");

  const api = new Api();
  const [firstCases = [], ...moreCases] = inBatches(
    testCases,
    CASES_PER_REQUEST,
  );
  const [firstConversations = [], ...moreConversations] = inBatches(
    conversationalTestCases,
    CONVERSATIONS_PER_REQUEST,
  );
  const result = await api.sendRequest(
    HttpMethods.POST,
    Endpoints.TEST_RUN_ENDPOINT,
    {
      testCases: firstCases,
      conversationalTestCases: firstConversations,
      ...summary,
    },
  );
  const link = result?.link ?? null;
  const testRunId = result?.data?.id;
  if (!testRunId)
    throw new DeepEvalError("Confident AI didn't return the test run's id.");
  try {
    const add = (batch: {
      testCases: unknown[];
      conversationalTestCases: unknown[];
    }) =>
      api.sendRequest(HttpMethods.PUT, Endpoints.TEST_RUN_ENDPOINT, {
        testRunId,
        ...batch,
      });
    for (const batch of moreCases)
      await add({ testCases: batch, conversationalTestCases: [] });
    for (const batch of moreConversations)
      await add({ testCases: [], conversationalTestCases: batch });
  } catch (error) {
    throw new IncompleteUploadError(
      `Some test cases couldn't be sent to Confident AI. The incomplete test run is at ${link}: ${(error as Error).message}`,
    );
  }
  if (link && !silent)
    console.log(`\n✅ Test run posted to Confident AI: ${link}`);
  return { link, testRunId };
}

/** Throws when it can't be uploaded, so that it isn't taken for a success. */
export async function postPersistedTestRun(
  persisted: PersistedCase[],
  runDuration: number,
  options: PostTestRunOptions = {},
): Promise<PostedTestRun> {
  const singleTurn = persisted.filter(({ conversational }) => !conversational);
  const multiTurn = persisted.filter(({ conversational }) => conversational);
  const hasBoth = [singleTurn, multiTurn].every((cases) =>
    cases.some(({ displayOnly }) => !displayOnly),
  );
  if (!hasBoth) return sendTestRun(persisted, runDuration, options);

  // Confident AI takes one kind in a test run.
  // Only conversations are streamed.
  const first = await sendTestRun(singleTurn, runDuration, {
    ...options,
    stream: undefined,
  });
  if (!first.testRunId) return first;
  try {
    const second = await sendTestRun(multiTurn, runDuration, options);
    return { ...first, otherTestRunId: second.testRunId ?? undefined };
  } catch (error) {
    throw new IncompleteUploadError(
      `The single-turn test cases are at ${first.link}, but the multi-turn ones couldn't be sent to Confident AI: ${(error as Error).message}`,
    );
  }
}

function arenaMetricData(
  r: ArenaCaseResult,
  contestantName: string,
  metricName: string,
): ApiMetricData {
  const won = r.winner === contestantName;
  return {
    name: metricName,
    threshold: 1,
    strictMode: true,
    flaky: false,
    evaluationModel: r.evaluationModel,
    evaluationCost: r.evaluationCost,
    inputTokenCount: r.inputTokenCount,
    outputTokenCount: r.outputTokenCount,
    verboseLogs: r.verboseLogs,
    ...(r.error != null
      ? { success: false, error: r.error }
      : { success: won, score: won ? 1 : 0, reason: r.reason }),
  };
}

export async function postExperiment(
  results: ArenaCaseResult[],
  metricName: string,
  name: string,
): Promise<{ link: string | null }> {
  const apiKey = process.env.CONFIDENT_API_KEY;
  if (!apiKey || apiKey.trim() === "" || results.length === 0) {
    return { link: null };
  }

  const runMap = new Map<string, ContestantRun>();
  const ensure = (n: string): ContestantRun => {
    let e = runMap.get(n);
    if (!e) {
      e = {
        identifier: n,
        testCases: [],
        scores: [],
        passes: 0,
        fails: 0,
        errors: 0,
        testPassed: 0,
        testFailed: 0,
        runDuration: 0,
        evaluationCost: 0,
        hasCost: false,
        hyperparameters: {},
      };
      runMap.set(n, e);
    }
    return e;
  };

  for (const r of results) {
    for (const contestant of r.testCase.contestants) {
      const e = ensure(contestant.name);
      const won = r.winner === contestant.name;
      const md = arenaMetricData(r, contestant.name, metricName);
      const tc = contestant.testCase;
      e.testCases.push({
        name: tc.name ?? `test_case_${r.index}`,
        input: tc.input,
        actualOutput: tc.actualOutput,
        expectedOutput: tc.expectedOutput,
        context: tc.context,
        retrievalContext: resolveRetrievalContext(tc.retrievalContext),
        toolsCalled: tc.toolsCalled?.map(convertTool),
        expectedTools: tc.expectedTools?.map(convertTool),
        success: md.success,
        metricsData: [md],
        runDuration: r.runDuration,
        evaluationCost: md.evaluationCost,
        order: r.index,
      });
      e.runDuration += r.runDuration;
      if (r.error != null) {
        e.errors += 1;
      } else {
        e.scores.push(won ? 1 : 0);
        if (won) {
          e.passes += 1;
          e.testPassed += 1;
        } else {
          e.fails += 1;
          e.testFailed += 1;
        }
      }
      if (md.evaluationCost != null) {
        e.evaluationCost += md.evaluationCost;
        e.hasCost = true;
      }
      if (contestant.hyperparameters) {
        Object.assign(e.hyperparameters, contestant.hyperparameters);
      }
    }
  }

  for (const { hyperparameters } of runMap.values())
    await resolveHyperparameters(hyperparameters);
  const testRuns = [...runMap.values()].map((e) => ({
    testCases: e.testCases,
    conversationalTestCases: [],
    metricsScores: [
      {
        metric: metricName,
        scores: e.scores,
        passes: e.passes,
        fails: e.fails,
        errors: e.errors,
      },
    ],
    identifier: e.identifier,
    testPassed: e.testPassed,
    testFailed: e.testFailed,
    runDuration: e.runDuration,
    evaluationCost: e.hasCost ? e.evaluationCost : undefined,
    hyperparameters: Object.keys(e.hyperparameters).length
      ? processHyperparameters(e.hyperparameters)
      : undefined,
  }));

  const result = await new Api().sendRequest(
    HttpMethods.POST,
    Endpoints.EXPERIMENT_ENDPOINT,
    { testRuns, name },
  );
  const link = result?.link ?? null;
  if (link) console.log(`\n✓ Done 🎉! View results on ${link}`);
  return { link };
}
