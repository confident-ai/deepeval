import { expectationEvidence } from "@/evaluate/expectations";
// Metric result caching, the TS counterpart of Python's
// `deepeval/test_run/cache.py`. A result is reusable only when both the test
// case content and the metric's configuration are unchanged.

import * as fs from "fs";
import * as path from "path";
import type { ZodType } from "zod";
import { CACHE_FILE, HIDDEN_DIR } from "@/constants";
import { isReadOnlyFileSystem } from "@/config/utils";
import { getLogger } from "@/logger";
import { ConversationalTestCase, resolveRetrievalContext } from "@/test-case";
import type {
  BaseClassifier,
  Classification,
} from "@/classifiers/base-classifier";
import type { BaseMetricCore } from "@/metrics/base-metrics";
import { toJsonSchema } from "@/models/utils";
import type { AnyTestCase, MetricData } from "@/evaluate/types";

const logger = getLogger("deepeval.cache");
/** Bumped when older entries could be reused for something else. */
const CACHE_VERSION = 2;

/** The metric knobs that change a score. */
interface MetricConfiguration {
  evalMode?: string;
  threshold?: number | null;
  evaluationModel?: string;
  strictMode: boolean;
  includeReason: boolean;
  criteria?: string | null;
  evaluationSteps?: string[] | null;
  evaluationParams?: string[] | null;
  rubric?: unknown[] | null;
  expectedSchema?: Record<string, unknown> | null;
  topLogprobs?: number | null;
  /** Fingerprint of the user's prompt overrides, never the functions. */
  evaluationTemplate?: string | null;
  /** The metric's own options, as JSON. */
  options?: string;
}

/** Read off a metric without importing the metric classes into the cache. */
interface MetricDefinition {
  criteria?: string;
  evaluationSteps?: string[];
  evaluationParams?: string[];
  rubric?: unknown[];
  expectedSchema?: ZodType;
  topLogprobs?: number;
  evaluationTemplate?: unknown;
}

interface CachedMetric {
  metricData: MetricData;
  configuration: MetricConfiguration;
}

interface CachedClassifications {
  /** The classifier's. */
  name: string;
  classifications: Classification[];
  /** As JSON. */
  configuration: string;
}

interface CacheFile {
  version: number;
  testCases: Record<string, CachedMetric[]>;
  /** Not in a file from before there were classifiers. */
  classifications?: Record<string, CachedClassifications[]>;
}

function cachePath(): string {
  return path.join(process.cwd(), HIDDEN_DIR, CACHE_FILE);
}

let loaded: CacheFile | null = null;
const pending = new Map<string, CachedMetric[]>();
const pendingClassifications = new Map<string, CachedClassifications[]>();

function emptyCache(): CacheFile {
  return { version: CACHE_VERSION, testCases: {} };
}

function readCache(): CacheFile {
  if (loaded) return loaded;
  try {
    const raw = fs.readFileSync(cachePath(), "utf-8");
    const parsed = JSON.parse(raw) as CacheFile;
    loaded =
      parsed.version === CACHE_VERSION && parsed.testCases
        ? parsed
        : emptyCache();
  } catch {
    loaded = emptyCache();
  }
  return loaded;
}

/**
 * As in Python, only plain single-turn results are cached. The key can't cover
 * a trace, or everything a conversational metric reads.
 */
function isCacheable(testCase: AnyTestCase): boolean {
  return (
    !(testCase instanceof ConversationalTestCase) &&
    testCase._traceDict === undefined &&
    testCase._traceRootSpans === undefined
  );
}

/** Identity for a test case: every field a metric can read. */
export function testCaseCacheKey(testCase: AnyTestCase): string {
  const fields = fieldsMetricsRead(testCase);
  if (!testCase.expectations) return JSON.stringify(fields);
  return JSON.stringify({
    ...fields,
    expectations: testCase.expectations.toJSON(),
    evidence: expectationEvidence(testCase),
  });
}

function fieldsMetricsRead(testCase: AnyTestCase): Record<string, unknown> {
  if (testCase instanceof ConversationalTestCase) {
    return {
      turns: testCase.turns.map((turn) => ({
        role: turn.role,
        content: turn.content,
        retrievalContext: resolveRetrievalContext(turn.retrievalContext),
      })),
      scenario: testCase.scenario,
      expectedOutcome: testCase.expectedOutcome,
    };
  }
  return {
    input: testCase.input,
    actualOutput: testCase.actualOutput,
    expectedOutput: testCase.expectedOutput,
    context: testCase.context,
    retrievalContext: resolveRetrievalContext(testCase.retrievalContext),
    toolsCalled: testCase.toolsCalled,
    expectedTools: testCase.expectedTools,
    metadata: testCase.metadata,
    tags: testCase.tags,
    mcpServers: testCase.mcpServers,
    mcpToolsCalled: testCase.mcpToolsCalled,
    mcpResourcesCalled: testCase.mcpResourcesCalled,
    mcpPromptsCalled: testCase.mcpPromptsCalled,
  };
}

/**
 * Prompt overrides change what the judge is asked, so a cached score is only
 * reused for the same overrides. Functions are keyed on their source text
 * (same `String(fn)` per key), stored as JSON-ready strings — mirroring how
 * `expectedSchema` is stored JSON-ready rather than as a Zod object.
 */
function templateFingerprint(override: unknown): string | null {
  if (override == null) return null;
  if (typeof override !== "object") return String(override);
  return JSON.stringify(
    Object.keys(override as Record<string, unknown>)
      .sort()
      .map((key) => [key, String((override as Record<string, unknown>)[key])]),
  );
}

/** `undefined` for a metric whose results can't be reused. */
function metricConfiguration(
  metric: BaseMetricCore,
): MetricConfiguration | undefined {
  const options = metric.cacheConfiguration();
  if (!options) return undefined;
  const definition = metric as BaseMetricCore & MetricDefinition;
  return {
    evalMode: metric.evalMode,
    threshold: metric.threshold,
    evaluationModel: metric.evaluationModel,
    strictMode: metric.strictMode,
    includeReason: metric.includeReason,
    criteria: definition.criteria ?? null,
    evaluationSteps:
      definition.criteria == null ? (definition.evaluationSteps ?? null) : null,
    evaluationParams: definition.evaluationParams ?? null,
    rubric: definition.rubric ?? null,
    expectedSchema: definition.expectedSchema
      ? toJsonSchema(definition.expectedSchema)
      : null,
    // GEval's score is the log-prob weighted expectation over these
    // alternatives (g-eval/utils.ts), so it belongs beside the other knobs.
    topLogprobs: definition.topLogprobs ?? null,
    evaluationTemplate: templateFingerprint(definition.evaluationTemplate),
    options: JSON.stringify({ flaky: metric.flaky, ...options }),
  };
}

/** Compares JSON values, so a configuration read back from disk still matches. */
function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
}

function sameConfiguration(
  a: MetricConfiguration,
  b: MetricConfiguration,
): boolean {
  return (
    a.evalMode === b.evalMode &&
    a.threshold === b.threshold &&
    a.evaluationModel === b.evaluationModel &&
    a.strictMode === b.strictMode &&
    a.includeReason === b.includeReason &&
    sameValue(a.criteria, b.criteria) &&
    sameValue(a.evaluationSteps, b.evaluationSteps) &&
    sameValue(a.evaluationParams, b.evaluationParams) &&
    sameValue(a.rubric, b.rubric) &&
    sameValue(a.expectedSchema, b.expectedSchema) &&
    sameValue(a.topLogprobs, b.topLogprobs) &&
    sameValue(a.evaluationTemplate, b.evaluationTemplate) &&
    a.options === b.options
  );
}

export function getCachedMetricData(
  testCase: AnyTestCase,
  metric: BaseMetricCore,
): MetricData | null {
  if (!isCacheable(testCase)) return null;
  const entries = readCache().testCases[testCaseCacheKey(testCase)];
  if (!entries) return null;
  const configuration = metricConfiguration(metric);
  if (!configuration) return null;
  const hit = entries.find(
    (entry) =>
      entry.metricData.name === metric.name &&
      sameConfiguration(entry.configuration, configuration),
  );
  return hit ? hit.metricData : null;
}

/** Buffers the result; {@link flushCache} does the single write per run. */
export function cacheMetricData(
  testCase: AnyTestCase,
  metric: BaseMetricCore,
  metricData: MetricData,
): void {
  if (metricData.error || metricData.skipped || !isCacheable(testCase)) return;
  const configuration = metricConfiguration(metric);
  if (!configuration) return;
  const key = testCaseCacheKey(testCase);
  const entry: CachedMetric = { metricData, configuration };
  const existing = pending.get(key) ?? [];
  pending.set(key, [
    ...existing.filter(
      (candidate) =>
        !(
          candidate.metricData.name === metricData.name &&
          sameConfiguration(candidate.configuration, entry.configuration)
        ),
    ),
    entry,
  ]);
}

/** Its functions, such as prompt overrides, count as their source text. */
const classifierConfiguration = (
  classifier: BaseClassifier,
): string | undefined =>
  JSON.stringify(classifier.cacheConfiguration(), (_key, value) =>
    typeof value === "function" ? String(value) : value,
  );

const isSameClassifier = (
  a: Omit<CachedClassifications, "classifications">,
  b: Omit<CachedClassifications, "classifications">,
) => a.name === b.name && a.configuration === b.configuration;

export function getCachedClassifications(
  testCase: AnyTestCase,
  classifier: BaseClassifier,
): Classification[] | null {
  const configuration = classifierConfiguration(classifier);
  if (configuration === undefined || !isCacheable(testCase)) return null;
  const { name } = classifier;
  const entries = readCache().classifications?.[testCaseCacheKey(testCase)];
  const hit = entries?.find((entry) =>
    isSameClassifier(entry, { name, configuration }),
  );
  // The caller can change what it gets.
  return hit?.classifications.length
    ? structuredClone(hit.classifications)
    : null;
}

export function cacheClassifications(
  testCase: AnyTestCase,
  classifier: BaseClassifier,
  classifications: Classification[],
): void {
  const configuration = classifierConfiguration(classifier);
  if (configuration === undefined || !isCacheable(testCase)) return;
  const key = testCaseCacheKey(testCase);
  const entry = { name: classifier.name, classifications, configuration };
  pendingClassifications.set(key, [
    ...(pendingClassifications.get(key) ?? []).filter(
      (other) => !isSameClassifier(other, entry),
    ),
    entry,
  ]);
}

export function flushCache(): void {
  if (pending.size === 0 && pendingClassifications.size === 0) return;
  if (isReadOnlyFileSystem()) {
    pending.clear();
    pendingClassifications.clear();
    return;
  }

  // Re-read: sibling vitest workers may have flushed since we loaded it.
  let onDisk: CacheFile;
  try {
    onDisk = JSON.parse(fs.readFileSync(cachePath(), "utf-8")) as CacheFile;
    if (onDisk.version !== CACHE_VERSION || !onDisk.testCases) {
      onDisk = emptyCache();
    }
  } catch {
    onDisk = emptyCache();
  }

  for (const [key, entries] of pending) {
    const merged = (onDisk.testCases[key] ?? []).filter(
      (candidate) =>
        !entries.some(
          (entry) =>
            entry.metricData.name === candidate.metricData.name &&
            sameConfiguration(entry.configuration, candidate.configuration),
        ),
    );
    onDisk.testCases[key] = [...merged, ...entries];
  }
  for (const [key, entries] of pendingClassifications) {
    onDisk.classifications ??= {};
    const others = (onDisk.classifications[key] ?? []).filter(
      (other) => !entries.some((entry) => isSameClassifier(entry, other)),
    );
    onDisk.classifications[key] = [...others, ...entries];
  }

  try {
    fs.mkdirSync(path.dirname(cachePath()), { recursive: true });
    fs.writeFileSync(cachePath(), JSON.stringify(onDisk), "utf-8");
    pending.clear();
    pendingClassifications.clear();
    loaded = onDisk;
  } catch (error) {
    logger.warning(`Could not write ${CACHE_FILE}`, error as Error);
  }
}

export function clearCache(): void {
  pending.clear();
  pendingClassifications.clear();
  loaded = null;
  if (isReadOnlyFileSystem()) return;
  try {
    fs.rmSync(cachePath(), { force: true });
  } catch {}
}

let exitHookRegistered = false;

/** Metrics also run outside `deepeval test run`, where nothing else flushes. */
export function ensureCacheFlushedOnExit(): void {
  if (exitHookRegistered) return;
  exitHookRegistered = true;
  process.once("exit", () => flushCache());
}
