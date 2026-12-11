// ToolUseMetric scoring (a port of Python's tests/test_core/test_tool_use_metric.py):
// argument correctness is only scored on interactions that called a tool, so a
// conversation with no tool calls is scored on tool selection alone.

import { ToolUseMetric } from "@/metrics";
import { ConversationalTestCase, ToolCall, Turn } from "@/test-case";
import { ScriptedLLM } from "./system-one-fakes";

const WEATHER = new ToolCall({
  name: "get_weather",
  description: "Look up the weather for a city.",
});

function judge(toolSelection: number, argumentCorrectness: number) {
  return new ScriptedLLM((prompt: string) => {
    if (prompt.includes("assessing the **Tool Argument Quality**")) {
      return { score: argumentCorrectness, reason: "Arguments evaluated." };
    }
    if (prompt.includes("assessing the **Tool Selection Quality**")) {
      return { score: toolSelection, reason: "Tool selection evaluated." };
    }
    return { reason: "Summary reason." };
  });
}

function metric(model: ScriptedLLM, strictMode = false) {
  return new ToolUseMetric({
    availableTools: [WEATHER],
    model,
    evalMode: "llm",
    strictMode,
    showIndicator: false,
  });
}

const noToolCalls = () =>
  new ConversationalTestCase({
    turns: [
      new Turn({ role: "user", content: "Hi, who are you?" }),
      new Turn({ role: "assistant", content: "I'm a weather assistant." }),
    ],
  });

const withToolCall = () =>
  new ConversationalTestCase({
    turns: [
      new Turn({ role: "user", content: "Weather in Paris?" }),
      new Turn({
        role: "assistant",
        content: "It's sunny in Paris.",
        toolsCalled: [
          new ToolCall({
            name: "get_weather",
            inputParameters: { city: "Paris" },
          }),
        ],
      }),
    ],
  });

describe("ToolUseMetric", () => {
  it("scores tool selection alone when no tool was called", async () => {
    const model = judge(1, 0.2);
    const m = metric(model);
    const score = await m.measure(noToolCalls());
    expect(score).toBe(1);
    expect(m.success).toBe(true);
    expect(
      model.prompts.some((p) =>
        p.includes("assessing the **Tool Argument Quality**"),
      ),
    ).toBe(false);
  });

  it("still fails when tool selection was wrong and no tool was called", async () => {
    const m = metric(judge(0.25, 1));
    const score = await m.measure(noToolCalls());
    expect(score).toBe(0.25);
    expect(m.success).toBe(false);
  });

  it("takes the lower of the two scores when a tool was called", async () => {
    const m = metric(judge(1, 0.4));
    const score = await m.measure(withToolCall());
    expect(score).toBe(0.4);
    expect(m.success).toBe(false);
  });
});
