import { describe, expect, it } from "@jest/globals";
import type { ZodType } from "zod";
import { GoalAccuracyMetric } from "@/metrics";
import { DeepEvalBaseLLM, type GenerationResult } from "@/models";
import { ConversationalTestCase, ToolCall, Turn } from "@/test-case";

class RecordingJudge extends DeepEvalBaseLLM {
  prompts: string[] = [];

  constructor() {
    super("recording-judge");
  }

  async generate<T = string>(
    prompt: string,
    schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    this.prompts.push(prompt);
    if (schema) {
      return { output: { score: 1, reason: "ok" } as T, cost: 0 };
    }
    return { output: "ok" as T, cost: 0 };
  }

  getModelName(): string {
    return "recording-judge";
  }
}

function countOccurrences(text: string, needle: string): number {
  return text.split(needle).length - 1;
}

describe("GoalAccuracyMetric step extraction", () => {
  it("sends each assistant turn and header exactly once in goal and plan prompts", async () => {
    const judge = new RecordingJudge();
    const metric = new GoalAccuracyMetric({
      model: judge,
      evalMode: "llm",
      includeReason: false,
      showIndicator: false,
    });
    const markers = ["STEP-A", "STEP-B", "STEP-C", "STEP-D", "STEP-E"];
    const turns = [
      new Turn({
        role: "user",
        content: "Book me a flight to Paris and a hotel.",
      }),
      ...markers.map(
        (m) => new Turn({ role: "assistant", content: `${m}: completed` }),
      ),
    ];

    await metric.measure(new ConversationalTestCase({ turns }));

    // First two prompts are goal accuracy and plan evaluation.
    expect(judge.prompts.length).toBeGreaterThanOrEqual(2);
    for (const prompt of judge.prompts.slice(0, 2)) {
      for (const marker of markers) {
        expect(countOccurrences(prompt, marker)).toBe(1);
      }
      expect(countOccurrences(prompt, "Assistant messages:")).toBe(1);
    }
  });

  it("scales linearly for 10 assistant turns without duplicating earlier turns", async () => {
    const judge = new RecordingJudge();
    const metric = new GoalAccuracyMetric({
      model: judge,
      evalMode: "llm",
      includeReason: false,
      showIndicator: false,
    });
    const markers = Array.from(
      { length: 10 },
      (_, i) => `TURN-${String(i).padStart(2, "0")}`,
    );
    const turns = [
      new Turn({ role: "user", content: "Run the 10-step checklist." }),
      ...markers.map(
        (m) => new Turn({ role: "assistant", content: `${m}: checked` }),
      ),
    ];

    await metric.measure(new ConversationalTestCase({ turns }));

    for (const prompt of judge.prompts.slice(0, 2)) {
      for (const marker of markers) {
        expect(countOccurrences(prompt, marker)).toBe(1);
      }
      expect(countOccurrences(prompt, "Assistant messages:")).toBe(1);
    }
  });

  it("does not duplicate toolsCalled across subsequent assistant turns", async () => {
    const judge = new RecordingJudge();
    const metric = new GoalAccuracyMetric({
      model: judge,
      evalMode: "llm",
      includeReason: false,
      showIndicator: false,
    });
    const turns = [
      new Turn({ role: "user", content: "Book flight and hotel." }),
      new Turn({
        role: "assistant",
        content: "STEP-1: searching flights",
        toolsCalled: [new ToolCall({ name: "search_flights" })],
      }),
      new Turn({
        role: "assistant",
        content: "STEP-2: booking hotel",
        toolsCalled: [new ToolCall({ name: "book_hotel" })],
      }),
      new Turn({ role: "assistant", content: "STEP-3: all confirmed" }),
    ];

    await metric.measure(new ConversationalTestCase({ turns }));

    for (const prompt of judge.prompts.slice(0, 2)) {
      expect(countOccurrences(prompt, "STEP-1")).toBe(1);
      expect(countOccurrences(prompt, "STEP-2")).toBe(1);
      expect(countOccurrences(prompt, "STEP-3")).toBe(1);
      expect(countOccurrences(prompt, "search_flights")).toBe(1);
      expect(countOccurrences(prompt, "book_hotel")).toBe(1);
      expect(countOccurrences(prompt, "Tools called:")).toBe(2);
      expect(countOccurrences(prompt, "Assistant messages:")).toBe(1);
    }
  });

  it("preserves single-turn prompt format with Assistant messages header", async () => {
    const judge = new RecordingJudge();
    const metric = new GoalAccuracyMetric({
      model: judge,
      evalMode: "llm",
      includeReason: false,
      showIndicator: false,
    });
    const turns = [
      new Turn({ role: "user", content: "Confirm my order status." }),
      new Turn({
        role: "assistant",
        content: "SINGLE-REPLY-OK: order shipped.",
      }),
    ];

    await metric.measure(new ConversationalTestCase({ turns }));

    for (const prompt of judge.prompts.slice(0, 2)) {
      expect(prompt).toContain(
        "Assistant messages: \nSINGLE-REPLY-OK: order shipped. \n",
      );
      expect(countOccurrences(prompt, "Assistant messages:")).toBe(1);
      expect(countOccurrences(prompt, "SINGLE-REPLY-OK: order shipped.")).toBe(
        1,
      );
    }
  });

  it("handles empty assistant turns and multiple unit interactions without leakage", async () => {
    const judge = new RecordingJudge();
    const metric = new GoalAccuracyMetric({
      model: judge,
      evalMode: "llm",
      includeReason: false,
      showIndicator: false,
    });
    const turns = [
      new Turn({ role: "user", content: "TASK-1" }),
      new Turn({ role: "assistant", content: "" }),
      new Turn({ role: "assistant", content: "U1-STEP-2" }),
      new Turn({ role: "user", content: "TASK-2" }),
      new Turn({ role: "assistant", content: "U2-STEP-1" }),
      new Turn({ role: "assistant", content: "U2-STEP-2" }),
    ];

    await metric.measure(new ConversationalTestCase({ turns }));

    expect(judge.prompts.length).toBeGreaterThanOrEqual(4);
    const [goalP1, goalP2, planP1, planP2] = judge.prompts.slice(0, 4);
    for (const p of [goalP1, planP1]) {
      expect(countOccurrences(p, "U1-STEP-2")).toBe(1);
      expect(p).not.toContain("U2-STEP-1");
      expect(countOccurrences(p, "Assistant messages:")).toBe(1);
    }
    for (const p of [goalP2, planP2]) {
      expect(countOccurrences(p, "U2-STEP-1")).toBe(1);
      expect(countOccurrences(p, "U2-STEP-2")).toBe(1);
      expect(p).not.toContain("U1-STEP-2");
      expect(countOccurrences(p, "Assistant messages:")).toBe(1);
    }
  });
});
