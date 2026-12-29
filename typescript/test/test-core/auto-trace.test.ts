import * as fs from "fs";
import { fileURLToPath } from "url";
import { context } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";
import { resetSettings } from "@/config/settings";
import { observe, updateCurrentTrace } from "@/tracing";
import { collectTurn, unwrapTurn } from "@/evaluate/test-run/turn";
import type { Trace } from "@/tracing/tracing";
import {
  automaticTracingHook,
  isTracingAutomatically,
  startAutomaticTracing,
  tracesAutomatically,
  withoutAutomaticTracing,
} from "@/tracing/otel/setup";

const llm = observe({
  type: "llm",
  name: "llm",
  fn: async (text: string) => `${text}!`,
});
const agent = observe({
  type: "agent",
  name: "my agent",
  fn: async (text: string) => {
    updateCurrentTrace({ tags: ["mine"] });
    return llm(text);
  },
});

afterEach(() => {
  delete process.env.DEEPEVAL_AUTO_TRACE;
  resetSettings();
});

describe("a turn is one trace", () => {
  test("model calls outside of any span are held together", async () => {
    const { traces } = await collectTurn(async () => {
      await llm("a");
      const last = await llm("b");
      return `answer: ${last}`;
    }, "question");
    expect(traces).toHaveLength(1);
    const [root] = traces[0].rootSpans;
    expect(root).toMatchObject({
      name: "Agent",
      input: "question",
      output: "answer: b!",
    });
    expect(root.children).toHaveLength(2);
  });

  test("without a result, the last call's output is the answer", async () => {
    const { traces } = await collectTurn(async () => {
      await llm("a");
      await llm("b");
    }, "question");
    expect(traces[0].rootSpans[0].output).toBe("b!");
  });

  test("an agent with a span of its own is left as it was", async () => {
    const { traces } = await collectTurn(() => agent("q"), "question");
    expect(traces).toHaveLength(1);
    expect(traces[0]).toMatchObject({ tags: ["mine"] });
    expect(traces[0].rootSpans).toHaveLength(1);
    expect(traces[0].rootSpans[0]).toMatchObject({
      name: "my agent",
      output: "q!",
      parentUuid: undefined,
    });
  });

  test("the agent's answer is judged, not its last model call's", () => {
    const traceWith = (output: string) =>
      ({
        output,
        rootSpans: [
          {
            name: "deepeval.turn",
            output: "It's Paris",
            children: [{ type: "llm", output: "Paris", children: [] }],
          },
        ],
      }) as unknown as Trace;
    const guessed = traceWith("Paris");
    unwrapTurn(guessed, "question", "It's Paris");
    expect(guessed.output).toBe("It's Paris");
    const chosen = traceWith("set by the user");
    unwrapTurn(chosen, "question", "It's Paris");
    expect(chosen.output).toBe("set by the user");
  });

  test("an agent is judged on what it returned, not what its model said", async () => {
    const processed = observe({
      type: "agent",
      name: "processed",
      fn: async (text: string) => `Final: ${await llm(text)}`,
    });
    const { traces } = await collectTurn(() => processed("q"), "question");
    expect(traces[0].output).toBe("Final: q!");
  });

  test("a turn that nothing was traced in has no trace", async () => {
    expect((await collectTurn(async () => "x", "question")).traces).toEqual([]);
  });

  test("an error in the agent still surfaces", async () => {
    await expect(
      collectTurn(async () => {
        throw new Error("agent down");
      }),
    ).rejects.toThrow("agent down");
  });
});

test("DEEPEVAL_AUTO_TRACE=false turns it off", () => {
  expect(tracesAutomatically()).toBe(true);
  process.env.DEEPEVAL_AUTO_TRACE = "false";
  resetSettings();
  expect(tracesAutomatically()).toBe(false);
  startAutomaticTracing();
  expect(isTracingAutomatically()).toBe(false);
  expect(
    withoutAutomaticTracing(() => isTracingSuppressed(context.active())),
  ).toBe(false);
});

test("the hook the workers load exists", () => {
  const hook = automaticTracingHook();
  expect(hook).toBeDefined();
  expect(fs.existsSync(fileURLToPath(hook as string))).toBe(true);
});
