import { Api, Endpoints, HttpMethods } from "@/confident/api";
import {
  ConversationalTestCase,
  type LLMTestCase,
  ToolCall,
  Turn,
  resolveRetrievalContext,
} from "@/test-case";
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

function buildMetricsScores(cases: { metricsData: MetricData[] }[]) {
  const map = new Map<
    string,
    { scores: number[]; passes: number; fails: number; errors: number }
  >();
  for (const { metricsData } of cases) {
    for (const m of withoutExpectations(metricsData)) {
      if (m.skipped) continue;
      const e = map.get(m.name) ?? {
        scores: [],
        passes: 0,
        fails: 0,
        errors: 0,
      };
      if (m.error) {
        e.errors += 1;
      } else {
        if (m.score != null) e.scores.push(m.score);
        // A score-only metric has no verdict, so it counts as neither.
        if (m.success === true) e.passes += 1;
        else if (m.success === false) e.fails += 1;
      }
      map.set(m.name, e);
    }
  }
  return [...map.entries()].map(([metric, e]) => ({ metric, ...e }));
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
    metricsData: withoutExpectations(metricsData).map(convertMetricData),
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
  const name = testCase.name ?? `test_case_${order}`;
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
  hyperparameters?: ProcessedHyperparameters;
  /** The run its conversations were streamed to, to finish. */
  stream?: SimulationStream;
}

async function sendTestRun(
  persisted: PersistedCase[],
  runDuration: number,
  { official, silent, identifier, hyperparameters, stream }: PostTestRunOptions,
): Promise<{ link: string | null; testRunId: string | null }> {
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
  // the turn's trace, not as test cases beside it. Filtering here also keeps them
  // out of the pass/fail counts and the aggregate scores.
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
    metricsScores: buildMetricsScores(postable),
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

  try {
    const api = new Api();
    const result = await api.sendRequest(
      HttpMethods.POST,
      Endpoints.TEST_RUN_ENDPOINT,
      { testCases, conversationalTestCases, ...summary },
    );
    const link = result?.link ?? null;
    const testRunId = result?.data?.id ?? null;
    if (link && !silent) {
      console.log(`\n✅ Test run posted to Confident AI: ${link}`);
    }
    return { link, testRunId };
  } catch (e) {
    console.warn(
      `Confident AI: failed to post test run — ${(e as Error).message}`,
    );
    return { link: null, testRunId: null };
  }
}

export async function postPersistedTestRun(
  persisted: PersistedCase[],
  runDuration: number,
  options: PostTestRunOptions = {},
): Promise<{ link: string | null; testRunId: string | null }> {
  return sendTestRun(persisted, runDuration, options);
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

  try {
    const api = new Api();
    const result = await api.sendRequest(
      HttpMethods.POST,
      Endpoints.EXPERIMENT_ENDPOINT,
      { testRuns, name },
    );
    const link = result?.link ?? null;
    if (link) console.log(`\n✓ Done 🎉! View results on ${link}`);
    return { link };
  } catch (e) {
    console.warn(
      `Confident AI: failed to post experiment — ${(e as Error).message}`,
    );
    return { link: null };
  }
}
