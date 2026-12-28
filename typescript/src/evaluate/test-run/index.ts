export {
  runMetrics,
  runTestCaseMetrics,
  runCallbackMetrics,
  evaluateCase,
  type MetricsOutcome,
  type ToPassTarget,
  type ToPassCallback,
  type ToPassTask,
  type ToPassOptions,
} from "@/evaluate/test-run/run-metrics";
export { onTestRunEnd, runTestRunEndHooks } from "@/evaluate/test-run/hooks";
export { buildFailureMessage } from "@/evaluate/test-run/errors";
export { globalResultCollector } from "@/evaluate/test-run/collector";
export {
  persistCase,
  readPersistedCases,
  wrapUpTestRun,
  getResultsDir,
  type WrapUpOptions,
} from "@/evaluate/test-run/store";
export {
  saveLatestTestRun,
  readLatestTestRun,
  deleteLatestTestRun,
  exportTestRunJson,
  exportTestRun,
  type ExportedTestRun,
  type LocalTestRun,
} from "@/evaluate/test-run/local";
export {
  beginTraceCapture,
  endTraceCapture,
  isCapturingTraces,
  getCapturedTraces,
  getLatestCapturedTrace,
  collectTracesFrom,
} from "@/evaluate/test-run/trace-scope";
// `deepeval/vitest` has to take this from here. Vitest can load a second copy of
// any file the integration imports itself, and tracing that starts in a copy
// isn't seen by `observe`. What an imported file requires is never a copy.
export { startAutomaticTracing } from "@/tracing/otel/setup";
