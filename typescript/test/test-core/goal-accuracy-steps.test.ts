// GoalAccuracyMetric must send each assistant turn to the judge exactly once.
// Regression test for #3928 (TypeScript side). Uses a scripted judge, so it
// needs no API key.

import { describe, expect, it } from "@jest/globals";
import { GoalAccuracyMetric } from "@/metrics";
import { formatStepsTaken } from "@/metrics/goal-accuracy/goal-accuracy";
import { printToolsCalled } from "@/metrics/utils";
import { ConversationalTestCase, ToolCall, Turn } from "@/test-case";
import { ScriptedLLM } from "./system-one-fakes";

const judge = () => new ScriptedLLM({ score: 1, reason: "ok" });

const metricWith = (model: ScriptedLLM) =>
  new GoalAccuracyMetric({
    model,
    evalMode: "llm",
    includeReason: false,
    showIndicator: false,
  });

const count = (text: string, needle: string) => text.split(needle).length - 1;

const scoringPrompts = (model: ScriptedLLM, marker: string) =>
  model.prompts.filter((p) => p.includes(marker));

describe("GoalAccuracyMetric steps taken", () => {
  it("sends each assistant turn, its tools and the header once per prompt", async () => {
    const model = judge();
    await metricWith(model).measure(
      new ConversationalTestCase({
        turns: [
          new Turn({ role: "user", content: "Book a flight and a hotel." }),
          new Turn({ role: "assistant", content: "STEP-A: searched flights" }),
          new Turn({
            role: "assistant",
            content: "STEP-B: booked the flight",
            toolsCalled: [new ToolCall({ name: "book_flight_tool" })],
          }),
          new Turn({ role: "assistant", content: "STEP-C: booked the hotel" }),
        ],
      }),
    );

    const prompts = scoringPrompts(model, "STEP-A");
    expect(prompts).toHaveLength(2); // goal prompt and plan prompt
    for (const prompt of prompts) {
      for (const step of ["STEP-A", "STEP-B", "STEP-C"]) {
        expect(count(prompt, step)).toBe(1);
      }
      expect(count(prompt, "book_flight_tool")).toBe(1);
      expect(count(prompt, "Assistant messages:")).toBe(1);
    }
  });

  it("leaves the single-turn prompt exactly as it was before the fix", async () => {
    const tool = new ToolCall({ name: "search_tool" });
    const model = judge();
    const metric = metricWith(model);
    await metric.measure(
      new ConversationalTestCase({
        turns: [
          new Turn({ role: "user", content: "Find flights to Paris." }),
          new Turn({
            role: "assistant",
            content: "STEP-A: searched flights",
            toolsCalled: [tool],
          }),
        ],
      }),
    );

    // How the steps were written before the fix (one assistant turn).
    const before =
      "Assistant messages: \n" +
      "STEP-A: searched flights \n" +
      `Tools called: \n${printToolsCalled([tool])} \n`;
    const userGoal = "User messages: \nFind flights to Paris.\n";
    const getPrompt = (
      metric as unknown as {
        getPrompt: (method: string, vars: Record<string, string>) => string;
      }
    ).getPrompt.bind(metric);
    const expected = ["get_accuracy_score", "get_plan_evaluation_score"].map(
      (method) => getPrompt(method, { task: userGoal, steps_taken: before }),
    );

    expect(new Set(scoringPrompts(model, "STEP-A"))).toEqual(new Set(expected));
  });

  it("keeps separate interactions separate", async () => {
    const model = judge();
    await metricWith(model).measure(
      new ConversationalTestCase({
        turns: [
          new Turn({ role: "user", content: "Book a flight." }),
          new Turn({ role: "assistant", content: "STEP-A: booked the flight" }),
          new Turn({ role: "user", content: "Now a hotel." }),
          new Turn({ role: "assistant", content: "STEP-B: booked the hotel" }),
        ],
      }),
    );

    const first = scoringPrompts(model, "STEP-A");
    const second = scoringPrompts(model, "STEP-B");
    expect(first).toHaveLength(2);
    expect(second).toHaveLength(2);
    expect(first.some((p) => p.includes("STEP-B"))).toBe(false);
    expect(second.some((p) => p.includes("STEP-A"))).toBe(false);
  });

  it("writes nothing when there are no assistant steps", () => {
    expect(formatStepsTaken([])).toBe("");
    expect(formatStepsTaken(["a \n", "b \n"])).toBe(
      "Assistant messages: \na \n\nb \n",
    );
  });
});
