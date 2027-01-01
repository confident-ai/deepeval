import { describe, expect, it } from "@jest/globals";
import {
  ConversationToolCorrectnessMetric,
  ToolCorrectnessMetric,
} from "@/metrics";
import {
  ConversationalTestCase,
  LLMTestCase,
  ToolCall,
  ToolCallParams,
  Turn,
} from "@/test-case";

type Case = [string, "input" | "output", unknown, unknown, number];
const cases: Case[] = [
  ["bool versus int", "input", { flag: true }, { flag: 1 }, 0],
  [
    "nested bool versus int",
    "input",
    { flag: [true, { value: false }] },
    { flag: [1, { value: 0 }] },
    0,
  ],
  [
    "partial bool versus int",
    "input",
    { flag: true, other: "ok" },
    { flag: 1, other: "ok" },
    0.5,
  ],
  ["empty array versus object", "input", { items: [] }, { items: {} }, 0],
  [
    "array versus numeric-key object",
    "input",
    { items: [1] },
    { items: { "0": 1 } },
    0,
  ],
  ["object versus empty array", "input", { items: {} }, { items: [] }, 0],
  [
    "partial array versus object",
    "input",
    { items: [], other: "ok" },
    { items: {}, other: "ok" },
    0.5,
  ],
  ["equal arrays", "input", { items: [1, true] }, { items: [1, true] }, 1],
  [
    "equal objects",
    "input",
    { items: { flag: true } },
    { items: { flag: true } },
    1,
  ],
  ["number parity", "input", { count: 1 }, { count: 1.0 }, 1],
  ["output bool versus int", "output", true, 1, 0],
  ["output array versus object", "output", [true], { "0": true }, 0],
  ["output empty object versus array", "output", {}, [], 0],
  ["output equal arrays", "output", [true, 1], [true, 1], 1],
];

describe.each(["single", "conversation"] as const)(
  "tool JSON types %s",
  (kind) => {
    describe.each(["unordered", "ordered", "exact"] as const)("%s", (mode) => {
      it.each(cases)("%s", async (_name, field, expected, called, score) => {
        const opts = {
          showIndicator: false,
          shouldExactMatch: mode === "exact",
          shouldConsiderOrdering: mode === "ordered",
          evaluationParams: [
            field === "input"
              ? ToolCallParams.INPUT_PARAMETERS
              : ToolCallParams.OUTPUT,
          ],
        };
        const args = field === "input" ? "inputParameters" : "output";
        const exp = new ToolCall({ name: "lookup", [args]: expected });
        const actual = new ToolCall({ name: "lookup", [args]: called });
        let result: number;
        if (kind === "single") {
          result = await new ToolCorrectnessMetric(opts).measure(
            new LLMTestCase({
              input: "Look it up",
              actualOutput: "done",
              toolsCalled: [actual],
              expectedTools: [exp],
            }),
          );
        } else {
          result = await new ConversationToolCorrectnessMetric(opts).measure(
            new ConversationalTestCase({
              turns: [
                new Turn({ role: "user", content: "Look it up" }),
                new Turn({
                  role: "assistant",
                  content: "done",
                  toolsCalled: [actual],
                }),
              ],
              expectedTools: [exp],
            }),
          );
        }
        expect(result).toBeCloseTo(mode === "exact" && score < 1 ? 0 : score);
      });
    });
  },
);
