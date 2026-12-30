import {
  buildExpectationsData,
  withExpectations,
  validateExpectationCoverage,
} from "@/evaluate/expectations";
import { MultiBar, type SingleBar, Presets } from "cli-progress";
import {
  BaseMetric,
  BaseMetricCore,
  BaseConversationalMetric,
} from "@/metrics";
import { checkAtLeastOneMetricHasThreshold } from "@/metrics/utils";
import {
  LLMTestCase,
  ConversationalTestCase,
  resolveRetrievalContext,
  type MCPServer,
} from "@/test-case";
import { DeepEvalError, MissingTestCaseParamsError } from "@/errors";
import {
  TestResult,
  MetricData,
  EvaluationResult,
  caseVerdict,
} from "@/evaluate/types";
import {
  AsyncConfig,
  DisplayConfig,
  ErrorConfig,
  CacheConfig,
  DEFAULT_ERROR_CONFIG,
  DEFAULT_CACHE_CONFIG,
  resolveAsyncConfig,
  resolveDisplayConfig,
} from "@/evaluate/configs";
import {
  printResultsTable,
  printHyperparametersWarning,
  printCompletionSummary,
  exportReport,
} from "@/evaluate/console-report";
import { buildTestCaseEntry } from "@/evaluate/confident";
import { canCopyClassifier, classifyTestCase } from "@/evaluate/classify";
import { processMcpServers } from "@/evaluate/mcp";
import { evaluateWithCollection } from "@/evaluate/metric-collection";
import type {
  BaseClassifier,
  Classification,
} from "@/classifiers/base-classifier";
import { validateClassifiers } from "@/classifiers/validate";
import { getLogger } from "@/logger";
import { joinCommandLineRun } from "@/evaluate/test-run/collector";
import { finishTestRun, offerInspect } from "@/evaluate/test-run/finish";
import { SimulationStream } from "@/evaluate/test-run/stream";
import { resolveLocalStoreMode } from "@/sqlite-store/mode";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";
import { canCopyMetric, copyMetric } from "@/metrics/copy";
import {
  resolveHyperparameters,
  type Hyperparameters,
} from "@/evaluate/hyperparameters";
import { mapWithConcurrency, shouldUseCache } from "@/env-flags";
import { Entrypoint, captureEvaluationRun, recordTestCase } from "@/telemetry";
import {
  cacheMetricData,
  ensureCacheFlushedOnExit,
  getCachedMetricData,
} from "@/evaluate/test-run/cache";
import { type EvaluatedCase } from "@/evaluate/types";
import { measureSystemOneBatch } from "@/metrics/system-one/batch";

const logger = getLogger("deepeval.evaluate");

type AnyTestCase = LLMTestCase | ConversationalTestCase;
type AnyMetric = BaseMetric | BaseConversationalMetric;

export interface EvaluateOptions {
  asyncConfig?: AsyncConfig;
  displayConfig?: DisplayConfig;
  errorConfig?: ErrorConfig;
  cacheConfig?: CacheConfig;
  /** Mark this as the official test run for the dataset on Confident AI. */
  official?: boolean;
  /** Names this test run so it can be found and compared on Confident AI. */
  identifier?: string;
  /** The model, prompt and settings that produced these outputs. */
  hyperparameters?: Hyperparameters;
  /**
   * Label each test case as well. One only passes or fails a test case that has
   * a label for it in its `expectedLabels`.
   */
  classifiers?: BaseClassifier[];
  /**
   * Evaluate on Confident AI instead, with the metrics of this collection. The
   * results are there, so `testResults` is empty.
   */
  metricCollection?: string;
  /** For every test case that has no `mcpServers` of its own. */
  mcpServers?: MCPServer[];
}

/** A conversational metric runs on a `ConversationalTestCase`; otherwise single-turn. */
export function metricMatchesCase(
  metric: AnyMetric,
  testCase: AnyTestCase,
): boolean {
  const caseIsConversational = testCase instanceof ConversationalTestCase;
  const metricIsConversational = metric instanceof BaseConversationalMetric;
  return caseIsConversational === metricIsConversational;
}

/**
 * Run `metrics` over `testCases` and collect the results. Accepts both
 * single-turn (`LLMTestCase` + `BaseMetric`) and conversational
 * (`ConversationalTestCase` + `BaseConversationalMetric`) inputs — each metric
 * only runs on the test-case type it matches.
 *
 * TS port of Python's `evaluate()`. Posts results to Confident AI as a TestRun
 * when logged in.
 */
export async function evaluate(
  testCases: AnyTestCase[],
  metrics: AnyMetric[] = [],
  options: EvaluateOptions = {},
): Promise<EvaluationResult> {
  return captureEvaluationRun(Entrypoint.EVALUATE, () =>
    runEvaluation(testCases, metrics, options),
  );
}

async function runEvaluation(
  testCases: AnyTestCase[],
  metrics: AnyMetric[],
  options: EvaluateOptions,
): Promise<EvaluationResult> {
  if (options.metricCollection !== undefined)
    return evaluateCases(testCases, metrics, options);
  const stream = SimulationStream.claim(testCases);
  try {
    const result = await evaluateCases(testCases, metrics, options, stream);
    await stream?.stopUnlessFinished();
    return result;
  } catch (error) {
    await stream?.stop("failed");
    throw error;
  }
}

async function evaluateCases(
  testCases: AnyTestCase[],
  metrics: AnyMetric[],
  options: EvaluateOptions,
  stream?: SimulationStream,
): Promise<EvaluationResult> {
  const { metricCollection, classifiers = [] } = options;
  validateInputs(testCases, metrics, options);
  processMcpServers(testCases, options.mcpServers);
  if (metricCollection !== undefined)
    return evaluateWithCollection(metricCollection, testCases, options);
  if (metrics.length && !testCases.some((c) => c.expectations?.hasConditions))
    checkAtLeastOneMetricHasThreshold(metrics);

  const hyperparameters = await resolveHyperparameters(options.hyperparameters);
  const display = resolveDisplayConfig(options.displayConfig);
  // Fails now, not after every metric has run, if results can't be saved.
  resolveLocalStoreMode();
  const asyncCfg = resolveAsyncConfig(options.asyncConfig);
  const errorCfg: Required<ErrorConfig> = {
    ...DEFAULT_ERROR_CONFIG,
    ...options.errorConfig,
  };
  const cacheCfg = resolveCacheConfig(options.cacheConfig);

  // Print each metric's description line once (mirrors Python's evaluate()).
  if (display.showIndicator) {
    for (const evaluator of [...metrics, ...classifiers]) {
      process.stderr.write(evaluator.describe() + "\n");
    }
  }

  const originalShowIndicator = metrics.map((m) => m.showIndicator);
  const originalVerboseMode = metrics.map((m) => m.verboseMode);
  const classifiersShowingIndicator = classifiers.filter(
    (classifier) => classifier.showIndicator,
  );
  const restoreMetrics = () => {
    metrics.forEach((m, i) => {
      m.showIndicator = originalShowIndicator[i];
      m.verboseMode = originalVerboseMode[i];
    });
    classifiersShowingIndicator.forEach((classifier) => {
      classifier.showIndicator = true;
    });
  };
  // During batch runs we show the batch bars, not each metric's own spinner.
  classifiersShowingIndicator.forEach((classifier) => {
    classifier.showIndicator = false;
  });
  metrics.forEach((m) => {
    m.showIndicator = false;
    if (options.displayConfig?.verboseMode !== undefined) {
      m.verboseMode = options.displayConfig.verboseMode;
    }
  });

  // Metrics keep their results on themselves, so test cases that run together
  // each get copies. The last one uses the originals, which leaves its results
  // on the metrics that were passed in.
  const uncopyable = [
    ...metrics.filter((m) => !canCopyMetric(m)),
    ...classifiers.filter((classifier) => !canCopyClassifier(classifier)),
  ];
  const maxConcurrent = uncopyable.length ? 1 : asyncCfg.maxConcurrent;
  if (uncopyable.length && asyncCfg.maxConcurrent > 1 && testCases.length > 1)
    logger.warning(
      `Evaluating one test case at a time, because these keep state that can't be copied: ${uncopyable.map((m) => m.name).join(", ")}.`,
    );
  const prepare = (testCase: AnyTestCase, index: number) => {
    const usesOriginals = maxConcurrent === 1 || index === testCases.length - 1;
    return {
      index,
      testCase,
      metrics: withExpectations(
        metrics
          .filter((m) => metricMatchesCase(m, testCase))
          .map((m) => (usesOriginals ? m : copyMetric(m))),
        testCase,
      ),
      classifiers: usesOriginals
        ? classifiers
        : classifiers.map((classifier) => classifier.copy()),
    };
  };
  let work: ReturnType<typeof prepare>[];
  try {
    work = testCases.map(prepare);
  } catch (error) {
    restoreMetrics();
    throw error;
  }
  const countOf = (w: (typeof work)[number]) =>
    w.metrics.length + w.classifiers.length;
  const total = work.reduce((sum, w) => sum + countOf(w), 0);

  // A nested progress: a top "Evaluating N test case(s)" bar + one
  // "🎯 Evaluating test case #i" bar per case (mirrors Python's rich progress).
  let multibar: MultiBar | null = null;
  let mainBar: SingleBar | null = null;
  let caseBars: SingleBar[] = [];
  if (display.showIndicator && total > 0) {
    const PURPLE = "\x1b[38;2;106;0;255m"; // filled
    const TRACK = "\x1b[38;2;70;70;82m"; // dim grey (empty track)
    const RESET = "\x1b[0m";
    const BARSIZE = 40;
    multibar = new MultiBar(
      {
        format: "{label} {bar} {percentage}% {duration_formatted}",
        // formatBar's return is used verbatim for {bar} (no string-slicing), so
        // per-char ANSI is safe here. Filled = bright purple, track = dim purple.
        formatBar: (progress, options) => {
          const size = options.barsize ?? BARSIZE;
          const filled = Math.round(progress * size);
          return (
            PURPLE +
            "━".repeat(filled) +
            TRACK +
            "━".repeat(size - filled) +
            RESET
          );
        },
        hideCursor: true,
        clearOnComplete: true,
        stream: process.stderr,
        barsize: BARSIZE,
      },
      Presets.shades_classic,
    );
    mainBar = multibar.create(work.length, 0, {
      label: `Evaluating ${work.length} test case(s)`,
    });
    caseBars = work.map((w, i) =>
      multibar!.create(Math.max(countOf(w), 1), 0, {
        label: `    🎯 Evaluating test case #${i}`,
      }),
    );
  }

  let evaluatedCases: EvaluatedCase[];
  const startTime = Date.now();
  try {
    evaluatedCases = await mapWithConcurrency(
      work,
      maxConcurrent,
      async (item) => {
        const { index, testCase, metrics: applicable } = item;
        recordTestCase(testCase);
        const caseBar = caseBars[index];
        const caseStart = Date.now();
        const metricsData = await measureTestCase(testCase, applicable, {
          errorCfg,
          cacheCfg,
          maxConcurrent: applicable.length,
          onDone: (count) => caseBar?.increment(count),
          onJevStart: multibar
            ? (label) => {
                const jevBar = multibar!.create(1, 0, { label });
                return () => multibar!.remove(jevBar);
              }
            : undefined,
        });
        const classifications = await classifyTestCase(
          testCase,
          item.classifiers,
          {
            errorCfg,
            cacheCfg,
            maxConcurrent: item.classifiers.length,
            onDone: () => caseBar?.increment(),
          },
        );
        caseBar?.update(Math.max(countOf(item), 1));
        mainBar?.increment();
        return {
          testCase,
          metricsData,
          classifications,
          runDuration: (Date.now() - caseStart) / 1000,
        };
      },
      asyncCfg.throttleValue * 1000,
    );
  } finally {
    multibar?.stop();
    restoreMetrics();
  }
  const runDuration = (Date.now() - startTime) / 1000;
  const testResults = evaluatedCases.map((evaluated, index) =>
    buildTestResult(
      index,
      evaluated.testCase,
      evaluated.metricsData,
      false,
      evaluated.classifications,
    ),
  );

  if (display.printResults) {
    printResultsTable(testResults, {
      truncatePassing: display.truncatePassingCases,
      display: display.displayOption,
    });
    printHyperparametersWarning(hyperparameters);
  }

  if (display.fileOutputDir && display.fileType) {
    exportReport(
      testResults,
      display.fileOutputDir,
      display.fileType,
      options.identifier,
    );
  }

  if (joinCommandLineRun(evaluatedCases, options.hyperparameters))
    return { testResults, confidentLink: null, testRunId: null };

  const entries = evaluatedCases.map(buildTestCaseEntry);
  const { link, testRunId, source } = await finishTestRun(
    entries,
    runDuration,
    {
      official: options.official,
      identifier: options.identifier,
      hyperparameters,
      resultsFolder: display.resultsFolder,
      resultsSubfolder: display.resultsSubfolder,
      stream,
    },
  );

  if (display.printResults && !link) {
    const tokenCost = testResults
      .flatMap((t) => [...(t.metricsData ?? []), ...(t.classifications ?? [])])
      .reduce((sum, m) => sum + (m.evaluationCost ?? 0), 0);
    const passed = testResults.filter((t) => t.success).length;
    printCompletionSummary({
      showLoginPrompt: !testCases.some((c) => c.expectations != null),
      runDuration,
      tokenCost,
      passed,
      failed: testResults.filter((t) => t.success === false).length,
    });
  }

  if (display.inspectAfterRun) await offerInspect(source, entries);
  return { testResults, confidentLink: link, testRunId };
}

function validateInputs(
  testCases: AnyTestCase[],
  metrics: AnyMetric[],
  { metricCollection, classifiers = [] }: EvaluateOptions,
): void {
  if (metricCollection !== undefined) {
    if (!metricCollection.trim())
      throw new DeepEvalError("'metricCollection' cannot be empty.");
    if (testCases.some((c) => c.expectations?.hasConditions))
      throw new DeepEvalError(
        "Case expectations require local evaluation; 'metricCollection' is not supported yet.",
      );
    if (metrics.length)
      throw new DeepEvalError(
        "You cannot provide both 'metricCollection' and 'metrics'.",
      );
    if (classifiers.length)
      throw new DeepEvalError(
        "You cannot provide both 'metricCollection' and 'classifiers'.",
      );
    return;
  }
  if (!metrics.length && !classifiers.length)
    validateExpectationCoverage(testCases);
  validateClassifiers(testCases, classifiers);
}

export interface MeasureTestCaseOptions {
  errorCfg: Required<ErrorConfig>;
  cacheCfg: Required<CacheConfig>;
  maxConcurrent: number;
  /** Called as metrics finish, with how many just did. */
  onDone: (count: number) => void;
  /** Show the batched Jev request(s) as one progress line; returns its clear. */
  onJevStart?: (label: string) => () => void;
}

/**
 * Run every metric on one test case. The test case's `system_one` metrics
 * share one Jev request (see `measureSystemOneBatch`); the rest measure
 * concurrently. Results keep the order of `metrics`.
 */
export async function measureTestCase(
  testCase: AnyTestCase,
  metrics: AnyMetric[],
  options: MeasureTestCaseOptions,
): Promise<MetricData[]> {
  const { errorCfg, cacheCfg } = options;
  const uncached = metrics.filter(
    (m) => !(cacheCfg.useCache && getCachedMetricData(testCase, m)),
  );
  uncached.forEach(resetResult);
  const batched = new Set(
    await withoutAutomaticTracing(() =>
      measureSystemOneBatch(uncached, testCase, {
        ...errorCfg,
        onStart: options.onJevStart,
      }),
    ),
  );
  if (batched.size > 0) options.onDone(batched.size);
  return mapWithConcurrency(metrics, options.maxConcurrent, async (m) =>
    batched.has(m)
      ? recordMetricData(m, testCase, cacheCfg)
      : runMetric(m, testCase, errorCfg, () => options.onDone(1), cacheCfg),
  );
}

/** One that couldn't be judged isn't a pass, unless it never gives a verdict. */
export const failedVerdict = (metric: BaseMetricCore): false | undefined =>
  metric.threshold === null ? undefined : false;

/** Fresh state per (metric, test case). */
function resetResult(metric: AnyMetric): void {
  metric.score = undefined;
  metric.success = undefined;
  metric.reason = undefined;
  metric.error = undefined;
  metric.skipped = false;
}

export async function runMetric(
  metric: AnyMetric,
  testCase: AnyTestCase,
  errorCfg: Required<ErrorConfig>,
  onDone: () => void,
  cacheCfg: Required<CacheConfig> = resolveCacheConfig(),
): Promise<MetricData> {
  if (cacheCfg.useCache) {
    const cached = getCachedMetricData(testCase, metric);
    if (cached) {
      onDone();
      return cached;
    }
  }

  resetResult(metric);

  try {
    // Dispatched in `evaluate`, so the metric matches the test case type.
    await withoutAutomaticTracing(() =>
      (metric.measure as (tc: AnyTestCase) => Promise<number>)(testCase),
    );
  } catch (e) {
    if (
      e instanceof MissingTestCaseParamsError &&
      errorCfg.skipOnMissingParams
    ) {
      metric.skipped = true;
    } else if (errorCfg.ignoreErrors) {
      metric.error = (e as Error).message;
      metric.success = failedVerdict(metric);
    } else {
      onDone();
      throw e;
    }
  }
  onDone();
  return recordMetricData(metric, testCase, cacheCfg);
}

function recordMetricData(
  metric: AnyMetric,
  testCase: AnyTestCase,
  cacheCfg: Required<CacheConfig>,
): MetricData {
  if (metric.score != null && !Number.isFinite(metric.score)) {
    metric.error ??= `The metric's score is ${metric.score}, which isn't a number between 0 and 1.`;
    metric.score = undefined;
    metric.success = failedVerdict(metric);
  }
  const metricData = buildMetricData(metric);
  if (cacheCfg.writeCache) {
    cacheMetricData(testCase, metric, metricData);
    ensureCacheFlushedOnExit();
  }
  return metricData;
}

export function resolveCacheConfig(
  config: CacheConfig = {},
): Required<CacheConfig> {
  return {
    useCache: config.useCache ?? shouldUseCache(),
    writeCache: config.writeCache ?? DEFAULT_CACHE_CONFIG.writeCache,
  };
}

function buildMetricData(metric: BaseMetricCore): MetricData {
  const metricData: MetricData = {
    name: metric.name,
    threshold: metric.threshold,
    // Score-only leaves `success` undefined; that absence is the verdict.
    success: metric.skipped ? true : metric.success,
    score: metric.score,
    reason: metric.reason,
    strictMode: metric.strictMode,
    flaky: metric.flaky,
    evaluationModel: metric.evaluationModel,
    evaluationCost: metric.evaluationCost,
    inputTokenCount: metric.inputTokens,
    outputTokenCount: metric.outputTokens,
    verboseLogs: metric.verboseLogs,
    error: metric.skipped ? undefined : metric.error,
    skipped: metric.skipped,
  };
  const expectationsData = buildExpectationsData(metric, metricData);
  return expectationsData ? { ...metricData, expectationsData } : metricData;
}

export function buildTestResult(
  index: number,
  testCase: AnyTestCase,
  metricsData: MetricData[],
  failed = false,
  classifications: Classification[] = [],
): TestResult {
  const results = {
    success: caseVerdict({ metricsData, classifications, failed }),
    metricsData,
    ...(classifications.length > 0 && { classifications }),
  };

  if (testCase instanceof ConversationalTestCase) {
    return {
      expectations: testCase.expectations,
      name: testCase.name ?? `test_case_${index}`,
      ...results,
      conversational: true,
      index,
      turns: testCase.turns,
    };
  }

  return {
    expectations: testCase.expectations,
    name: testCase.name ?? `test_case_${index}`,
    ...results,
    conversational: false,
    index,
    input: testCase.input,
    actualOutput: testCase.actualOutput,
    expectedOutput: testCase.expectedOutput,
    context: testCase.context,
    retrievalContext: resolveRetrievalContext(testCase.retrievalContext),
  };
}
