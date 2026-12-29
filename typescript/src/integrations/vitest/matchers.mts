import { BaseMetric, BaseConversationalMetric } from "@/metrics/index.js";
import {
  runMetrics,
  type ToPassOptions,
  type ToPassTarget,
} from "@/evaluate/test-run/index.js";

type AnyMetric = BaseMetric | BaseConversationalMetric;

function describeTarget(target: ToPassTarget): string {
  return typeof target === "function"
    ? "the callback's trace"
    : "the test case";
}

/**
 * `expect(golden).toPass([metric], { task: (g) => myAgent(g.input) })` — run the
 * app, evaluate the trace it produces against the golden.
 * `expect(() => myAgent(input)).toPass([metric], { golden })` — callback form;
 * prefer the golden subject above.
 * `expect(golden).toPass({ task })` — only the golden's own expectations.
 * `expect(testCase).toPass([metricA, metricB])` — evaluate a test case.
 */
export async function toPass(
  this: { isNot?: boolean; currentTestName?: string },
  received: ToPassTarget,
  metricsOrOptions: AnyMetric[] | ToPassOptions = [],
  maybeOptions: ToPassOptions = {},
) {
  // `toPass({ task })`, when the golden's own expectations are all there is.
  const [metrics, options] = Array.isArray(metricsOrOptions)
    ? [metricsOrOptions, maybeOptions]
    : [[], metricsOrOptions];
  const { pass, failureMessage } = await runMetrics(
    received,
    metrics,
    options,
    this.currentTestName,
  );
  return {
    pass,
    message: () =>
      pass
        ? `Expected ${describeTarget(received)} NOT to pass its metrics, but it did.`
        : failureMessage,
  };
}
