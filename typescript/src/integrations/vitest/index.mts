import { expect, afterAll, afterEach, beforeAll, beforeEach } from "vitest";
import type { BaseMetric, BaseConversationalMetric } from "@/metrics/index.js";
import { getIsRunningDeepEval } from "@/utils.js";
import {
  beginTraceCapture,
  endTraceCapture,
} from "@/evaluate/test-run/trace-scope.js";
import { toPass } from "@/integrations/vitest/matchers.mjs";
import {
  runTestRunEndHooks,
  type ToPassOptions,
} from "@/evaluate/test-run/index.js";
import { startAutomaticTracing } from "@/tracing/otel/setup.js";
import { DEEPEVAL_REPEAT } from "@/constants.js";
import { envNumber } from "@/env-flags.js";
import {
  Entrypoint,
  TELEMETRY_RUN_ID_ENV_VAR,
  beginEvaluationRun,
  flush,
} from "@/telemetry/index.js";

// Before the test file loads, since an integration it sets up would start
// confident-trace without automatic tracing.
if (getIsRunningDeepEval()) startAutomaticTracing();

type AnyMetric = BaseMetric | BaseConversationalMetric;

expect.extend({ toPass });

// One run scope per test file: this file is re-evaluated for each, and a worker
// in the threads pool never sees `process.on("exit")`. Every file's event
// carries the run id minted in global setup, so a session reads as one run.
let session: { finish: (error?: unknown) => void } | null = null;

beforeAll(() => {
  if (!getIsRunningDeepEval()) return;
  session = beginEvaluationRun(Entrypoint.VITEST, {
    runId: process.env[TELEMETRY_RUN_ID_ENV_VAR],
    // A test file with no deepeval assertions in it should stay silent.
    skipIfEmpty: true,
  });
});

interface RunnerTask {
  type: string;
  tasks?: RunnerTask[];
  repeats?: number;
}

function repeatTests(task: RunnerTask, repeats: number): void {
  if (task.type === "test") task.repeats = repeats;
  task.tasks?.forEach((child) => repeatTests(child, repeats));
}

// `--repeat`, which Vitest only has as an option on each test. The file is the
// last argument in every version, but the first only before Vitest 4.1, and
// newer ones insist on the first being destructured.
// eslint-disable-next-line no-empty-pattern
beforeAll(function ({}) {
  const repeat = envNumber(DEEPEVAL_REPEAT);
  if (!getIsRunningDeepEval() || !repeat || repeat <= 1) return;
  // eslint-disable-next-line prefer-rest-params
  const file = arguments[arguments.length - 1] as RunnerTask;
  repeatTests(file, repeat - 1);
});

afterAll(async () => {
  if (getIsRunningDeepEval()) await runTestRunEndHooks();
  session?.finish();
  session = null;
  // The worker is about to be torn down, so a buffered event would never leave.
  flush();
});

beforeEach(() => {
  if (getIsRunningDeepEval()) beginTraceCapture();
});
afterEach(() => {
  if (getIsRunningDeepEval()) endTraceCapture();
});

declare module "vitest" {
  interface Assertion<T = any> {
    toPass(metrics?: AnyMetric[], options?: ToPassOptions): Promise<T>;
    toPass(options: ToPassOptions): Promise<T>;
  }
  interface AsymmetricMatchersContaining {
    toPass(metrics?: AnyMetric[], options?: ToPassOptions): Promise<void>;
    toPass(options: ToPassOptions): Promise<void>;
  }
}

export { toPass } from "@/integrations/vitest/matchers.mjs";
