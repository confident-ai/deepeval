// strictMode in the multi-window turn metrics (a port of Python's
// tests/test_metrics/test_turn_metrics_strict_mode.py): the final score is
// binary, so one failing window fails the whole conversation.

import {
  TurnContextualPrecisionMetric,
  TurnContextualRecallMetric,
  TurnContextualRelevancyMetric,
  TurnFaithfulnessMetric,
} from "@/metrics";
import { ConversationalTestCase, Turn } from "@/test-case";
import { ScriptedLLM } from "./system-one-fakes";

// The judge passes everything about the first exchange and fails everything
// about the second, so window 1 scores 1 and window 2 scores 0.
function judge(prompt: string) {
  const verdict = prompt.includes("BRAVO") ? "no" : "yes";
  const marker = prompt.includes("BRAVO") ? "BRAVO" : "ALPHA";
  return {
    verdicts: [
      { statement: `${marker} statement`, verdict, reason: `${marker} reason` },
    ],
    truths: [`${marker} truth`],
    claims: [`${marker} claim`],
    reason: "scripted reason",
  };
}

function twoWindowTestCase(): ConversationalTestCase {
  return new ConversationalTestCase({
    turns: [
      new Turn({ role: "user", content: "Question ALPHA" }),
      new Turn({
        role: "assistant",
        content: "Answer ALPHA",
        retrievalContext: ["Context ALPHA"],
      }),
      new Turn({ role: "user", content: "Question BRAVO" }),
      new Turn({
        role: "assistant",
        content: "Answer BRAVO",
        retrievalContext: ["Context BRAVO"],
      }),
    ],
    expectedOutcome: "Answer both questions accurately.",
  });
}

const METRICS = [
  ["TurnContextualPrecisionMetric", TurnContextualPrecisionMetric],
  ["TurnContextualRecallMetric", TurnContextualRecallMetric],
  ["TurnContextualRelevancyMetric", TurnContextualRelevancyMetric],
  ["TurnFaithfulnessMetric", TurnFaithfulnessMetric],
] as const;

describe.each(METRICS)("%s strictMode", (_name, MetricClass) => {
  const build = (strictMode: boolean) =>
    new MetricClass({
      model: new ScriptedLLM(judge),
      evalMode: "llm",
      strictMode,
      includeReason: false,
      windowSize: 1,
      showIndicator: false,
    });

  it("scores 0 when any window fails", async () => {
    const metric = build(true);
    const score = await metric.measure(twoWindowTestCase());
    expect(score).toBe(0);
    expect(metric.score).toBe(0);
    expect(metric.success).toBe(false);
  });

  it("still averages the windows without strictMode", async () => {
    const metric = build(false);
    const score = await metric.measure(twoWindowTestCase());
    expect(score).toBe(0.5);
    expect(metric.success).toBe(true);
  });
});
