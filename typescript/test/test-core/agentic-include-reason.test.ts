// The agentic metrics read their score and reason from one judge call, so
// `includeReason: false` must drop that reason instead of reporting it
// (mirrors tests/test_metrics/test_agentic_include_reason.py).

import {
  PlanAdherenceMetric,
  PlanQualityMetric,
  StepEfficiencyMetric,
  TaskCompletionMetric,
} from "@/metrics";
import { LLMTestCase } from "@/test-case";
import { ScriptedLLM } from "./system-one-fakes";

const METRICS = [
  TaskCompletionMetric,
  StepEfficiencyMetric,
  PlanQualityMetric,
  PlanAdherenceMetric,
] as const;

/** One reply that satisfies every schema these metrics ask for. */
function judge(plan: string[]): ScriptedLLM {
  return new ScriptedLLM({
    task: "Book a table",
    outcome: "Table booked",
    plan,
    verdict: 0.8,
    score: 0.8,
    reason: "Judge explanation",
  });
}

function tracedCase(): LLMTestCase {
  const testCase = new LLMTestCase({
    input: "Book a table",
    actualOutput: "Table booked",
  });
  testCase._traceDict = {
    name: "agent",
    input: "Book a table",
    output: "Table booked",
    children: [],
  };
  return testCase;
}

describe.each(METRICS.map((m) => [m.name, m] as const))(
  "%s includeReason",
  (_name, MetricClass) => {
    it.each([true, false])(
      "reports the judge's reason only when includeReason is %p",
      async (includeReason) => {
        const metric = new MetricClass({
          model: judge(["Book a table"]),
          evalMode: "llm",
          includeReason,
          showIndicator: false,
        });

        await expect(metric.measure(tracedCase())).resolves.toBe(0.8);
        expect(metric.success).toBe(true);
        expect(metric.reason).toBe(
          includeReason ? "Judge explanation" : undefined,
        );
      },
    );
  },
);

describe.each(
  [PlanQualityMetric, PlanAdherenceMetric].map((m) => [m.name, m] as const),
)("%s with no plan in the trace", (_name, MetricClass) => {
  it.each([true, false])(
    "reports the no-plan reason only when includeReason is %p",
    async (includeReason) => {
      const metric = new MetricClass({
        model: judge([]),
        evalMode: "llm",
        includeReason,
        showIndicator: false,
      });

      await expect(metric.measure(tracedCase())).resolves.toBe(1);
      if (includeReason) {
        expect(metric.reason).toMatch(/no plans/);
      } else {
        expect(metric.reason).toBeUndefined();
      }
    },
  );
});
