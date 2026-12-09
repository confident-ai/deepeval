// strictMode is binary: the multi-window turn metrics must report 0 when any
// window fails, not the average of passing and failing windows (mirrors
// tests/test_metrics/test_turn_metrics_strict_mode.py).

import { TurnContextualPrecisionMetric } from "@/metrics/turn-contextual-precision/turn-contextual-precision";
import { TurnContextualRecallMetric } from "@/metrics/turn-contextual-recall/turn-contextual-recall";
import { TurnContextualRelevancyMetric } from "@/metrics/turn-contextual-relevancy/turn-contextual-relevancy";
import { TurnFaithfulnessMetric } from "@/metrics/turn-faithfulness/turn-faithfulness";
import { ConversationalTestCase, Turn } from "@/test-case";
import { ExplodingLLM } from "./system-one-fakes";

const METRICS = [
  TurnContextualPrecisionMetric,
  TurnContextualRecallMetric,
  TurnContextualRelevancyMetric,
  TurnFaithfulnessMetric,
] as const;

type TurnMetric = InstanceType<(typeof METRICS)[number]>;

function makeMetric(
  MetricClass: (typeof METRICS)[number],
  strictMode: boolean,
): TurnMetric {
  return new MetricClass({
    model: new ExplodingLLM(),
    evalMode: "llm",
    strictMode,
    includeReason: false,
    showIndicator: false,
    windowSize: 1,
  });
}

function twoWindowTestCase(): ConversationalTestCase {
  return new ConversationalTestCase({
    turns: [
      new Turn({ role: "user", content: "Question 1" }),
      new Turn({
        role: "assistant",
        content: "Answer 1",
        retrievalContext: ["Context 1"],
      }),
      new Turn({ role: "user", content: "Question 2" }),
      new Turn({
        role: "assistant",
        content: "Answer 2",
        retrievalContext: ["Context 2"],
      }),
    ],
    expectedOutcome: "Answer both questions accurately.",
  });
}

/** Stubs the per-window judge so each window scores as given, in order. */
function scoreWindows(metric: TurnMetric, windowScores: number[]) {
  const spy = jest.spyOn(
    metric as unknown as {
      getInteractionScore: () => Promise<unknown>;
    },
    "getInteractionScore",
  );
  for (const score of windowScores) {
    spy.mockResolvedValueOnce({
      score,
      reason: `window scored ${score}`,
      verdicts: [],
      claims: [],
      truths: [],
    });
  }
}

describe.each(METRICS)("%p strictMode", (MetricClass) => {
  it.each([
    [[1, 0], 0],
    [[1, 0.5], 0],
    [[1, 1], 1],
  ])(
    "scores windows %j as %p under strict mode",
    async (windowScores, expected) => {
      const metric = makeMetric(MetricClass, true);
      scoreWindows(metric, windowScores);

      await expect(metric.measure(twoWindowTestCase())).resolves.toBe(expected);
      expect(metric.score).toBe(expected);
      expect(metric.success).toBe(expected === 1);
    },
  );

  it("still averages the windows without strict mode", async () => {
    const metric = makeMetric(MetricClass, false);
    scoreWindows(metric, [1, 0]);

    await expect(metric.measure(twoWindowTestCase())).resolves.toBe(0.5);
  });
});
