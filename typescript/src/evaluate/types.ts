import type { Expectations } from "@/dataset/expectations";
import { z } from "zod";
import {
  Turn,
  LLMTestCase,
  ConversationalTestCase,
  ArenaTestCase,
  ToolCallType,
} from "@/test-case";
import type { Classification } from "@/classifiers/base-classifier";
import type { Hyperparameters } from "@/evaluate/hyperparameters";

// Mirrors deepeval/evaluate/types.py (+ test_run MetricData), trimmed to what
// the local runner needs today. Extend toward the Python shape as we grow.

export enum ExpectationKind {
  MUST = "MUST",
  MUST_NOT = "MUST_NOT",
}

export interface ExpectationVerdict {
  kind: ExpectationKind;
  condition: string;
  status: "pass" | "fail" | "unable_to_evaluate";
  reason: string;
  evidence: string;
}

export interface ExpectationsData {
  success?: boolean;
  score?: number;
  reason?: string;
  verdicts: ExpectationVerdict[];
  evaluationModel?: string;
  evaluationCost?: number;
  error?: string;
}

export interface MetricData {
  name: string;
  /** `null` = score-only. */
  threshold: number | null;
  success?: boolean;
  score?: number;
  reason?: string;
  strictMode: boolean;
  /** Recorded, but never fails its test case. */
  flaky: boolean;
  evaluationModel?: string;
  evaluationCost?: number;
  inputTokenCount?: number;
  outputTokenCount?: number;
  verboseLogs?: string;
  error?: string;
  skipped: boolean;
  expectationsData?: ExpectationsData;
}

/** Every uploaded metrics list goes through this. */
export function withoutExpectations(metricsData: MetricData[]): MetricData[] {
  return metricsData.filter((m) => m.expectationsData == null);
}

/** Flaky and score-only metrics don't vote. */
export function metricVotes(m: MetricData): boolean {
  return !m.flaky && m.success !== undefined;
}

/** A test case passes unless some voting metric actually failed. */
export function aggregateSuccess(metricsData: MetricData[]): boolean {
  return !metricsData.some(
    (m) => !m.skipped && metricVotes(m) && m.success === false,
  );
}

/**
 * Whether a test case passed. `undefined` when it only has classifications, and
 * expected none of them, so there's nothing to pass or fail.
 */
export function caseVerdict({
  metricsData,
  classifications = [],
  failed,
  componentFailed,
}: Pick<
  EvaluatedCase,
  "metricsData" | "classifications" | "failed" | "componentFailed"
>): boolean | undefined {
  const verdicts = classifications.map(({ success }) => success);
  if (
    failed ||
    componentFailed ||
    !aggregateSuccess(metricsData) ||
    verdicts.includes(false)
  )
    return false;
  const isUndecided =
    metricsData.every(({ skipped }) => skipped) &&
    verdicts.length > 0 &&
    !verdicts.includes(true);
  return isUndecided ? undefined : true;
}

export interface TestResult {
  expectations?: Expectations;
  name: string;
  /** Not set when nothing about the test case could pass or fail. */
  success?: boolean;
  metricsData: MetricData[] | null;
  /** One for each label its classifiers gave it. */
  classifications?: Classification[];
  conversational: boolean;
  index?: number;
  // single-turn fields
  input?: string;
  actualOutput?: string;
  expectedOutput?: string;
  context?: string[];
  retrievalContext?: string[];
  // conversational field
  turns?: Turn[];
}

export interface EvaluationResult {
  testResults: TestResult[];
  // Confident AI integration is not wired yet — placeholders for parity.
  confidentLink: string | null;
  testRunId: string | null;
}

// --- Confident AI posting payloads -----------------------------------------
// Defined as zod schemas: `z.infer` gives the type and `.parse(obj)` does the
// conversion (validating + stripping extra fields like `skipped`).

export const ApiToolCallSchema = z.object({
  name: z.string(),
  type: z.enum(ToolCallType).nullish(),
  description: z.string().nullish(),
  reasoning: z.string().nullish(),
  output: z.unknown(),
  inputParameters: z.record(z.string(), z.unknown()).nullish(),
  turn: z.number().int().nullish(),
});
export type ApiToolCall = z.infer<typeof ApiToolCallSchema>;

export const ApiMetricDataSchema = z.object({
  name: z.string(),
  threshold: z.number().nullish(),
  success: z.boolean().nullish(),
  score: z.number().nullish(),
  reason: z.string().nullish(),
  strictMode: z.boolean(),
  flaky: z.boolean().default(false),
  evaluationModel: z.string().nullish(),
  error: z.string().nullish(),
  evaluationCost: z.number().nullish(),
  inputTokenCount: z.number().nullish(),
  outputTokenCount: z.number().nullish(),
  verboseLogs: z.string().nullish(),
});
export type ApiMetricData = z.infer<typeof ApiMetricDataSchema>;

export const ApiClassificationSchema = z.object({
  name: z.string(),
  label: z.string().nullish(),
  expectedLabel: z.union([z.string(), z.array(z.string())]).nullish(),
  success: z.boolean().nullish(),
  reason: z.string().nullish(),
  newLabelDescription: z.string().nullish(),
  evidence: z.array(
    z.object({
      field: z.string(),
      quote: z.string(),
      note: z.string(),
      spanIndex: z.number().nullish(),
      turnIndex: z.number().nullish(),
      matched: z.boolean(),
    }),
  ),
  confidence: z.number().nullish(),
  evaluationModel: z.string().nullish(),
  error: z.string().nullish(),
  evaluationCost: z.number().nullish(),
  inputTokenCount: z.number().nullish(),
  outputTokenCount: z.number().nullish(),
});

export type AnyTestCase = LLMTestCase | ConversationalTestCase;

/** A test case paired with its metric results (input to `postTestRun`). */
export interface EvaluatedCase {
  testCase: AnyTestCase;
  metricsData: MetricData[];
  classifications?: Classification[];
  runDuration: number;
  /** The test it was judged in, to name it after. */
  testName?: string;
  /** The agent itself failed, so there was nothing to judge. */
  failed?: boolean;
  /** A metric on one of its spans failed, whose results aren't in this case. */
  componentFailed?: boolean;
  /** A serialized trace (TraceApi) to embed + link on the posted test case. */
  trace?: unknown;
  // True when this case is the trace scope rather than a single span.
  isTraceScope?: boolean;
  // Report this case locally but do not post it. Component (span) results belong
  displayOnly?: boolean;
}

/** A snapshot of one arena case's result, since the metric is reused (input to `postExperiment`). */
export interface ArenaCaseResult {
  testCase: ArenaTestCase;
  index: number;
  winner: string | null;
  reason?: string;
  error?: string;
  evaluationModel?: string;
  evaluationCost?: number;
  inputTokenCount?: number;
  outputTokenCount?: number;
  verboseLogs?: string;
  runDuration: number;
}

export interface ContestantRun {
  identifier: string;
  testCases: Record<string, unknown>[];
  scores: number[];
  passes: number;
  fails: number;
  errors: number;
  testPassed: number;
  testFailed: number;
  runDuration: number;
  evaluationCost: number;
  hasCost: boolean;
  hyperparameters: Hyperparameters;
}
