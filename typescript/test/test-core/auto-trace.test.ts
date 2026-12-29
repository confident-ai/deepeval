import * as fs from "fs";
import { fileURLToPath } from "url";
import { context } from "@opentelemetry/api";
import { isTracingSuppressed } from "@opentelemetry/core";
import { resetSettings } from "@/config/settings";
import { observe, updateCurrentTrace } from "@/tracing";
import { collectTurn, unwrapTurn } from "@/evaluate/test-run/turn";
import { derivedContent, TURN_SPAN, type Trace } from "@/tracing/tracing";
import { BasicTracerProvider } from "@opentelemetry/sdk-trace-base";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { collectTracesFrom } from "@/evaluate/test-run/trace-scope";
import { ConfidentAttr } from "@/tracing/attributes";
import {
  DeepEvalSpanBridge,
  LOCAL_SPAN_ATTRIBUTE,
  RemoteSpanExporter,
} from "@/tracing/otel/bridge";
import { traceAgentsInTests } from "@/tracing/otel/openai-agents";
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

  test("what the app returned is judged over what a framework recorded", () => {
    const child = { type: "agent", name: "run", output: "raw", children: [] };
    const trace = {
      output: "raw",
      rootSpans: [{ name: TURN_SPAN, output: "Final: raw", children: [child] }],
    } as unknown as Trace;
    derivedContent.set(trace, new Map([["output", "raw"]]));
    unwrapTurn(trace, "question", "Final: raw");
    expect(trace.rootSpans[0].name).toBe("run");
    expect(trace.output).toBe("Final: raw");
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

describe("a framework that only reports spans once they've ended", () => {
  const TRACE_ID = "a".repeat(32);
  const finished = (
    name: string,
    spanId: string,
    parentId?: string,
    traceId = TRACE_ID,
  ) =>
    ({
      name,
      spanContext: () => ({ traceId, spanId, traceFlags: 1 }),
      parentSpanContext: parentId && {
        traceId,
        spanId: parentId,
        traceFlags: 1,
      },
      startTime: [1, 0],
      // Children end first.
      endTime: [parentId ? 2 : 3, 0],
      status: { code: 0 },
      attributes: { [ConfidentAttr.SPAN_TYPE]: "agent" },
      events: [],
      instrumentationScope: { name: "confident-trace" },
    }) as unknown as ReadableSpan;

  test("has them put under the test they ran in, after it has ended", async () => {
    const bridge = new DeepEvalSpanBridge(() => true);
    const tracer = new BasicTracerProvider({
      spanProcessors: [bridge],
    }).getTracer("test");
    let parent = { traceId: "", spanId: "" };
    const { traces } = await collectTracesFrom(async () => {
      const span = tracer.startSpan("test", {
        attributes: { [ConfidentAttr.SPAN_TYPE]: "agent" },
      });
      parent = span.spanContext();
      span.end();
    });
    const { traceId, spanId } = parent;
    // Another run in the same test, which hasn't finished.
    bridge.adopt(
      finished("other step", "4".repeat(16), "3".repeat(16), traceId),
    );
    bridge.adopt(finished("step", "2".repeat(16), "1".repeat(16), traceId));
    expect(traces[0].rootSpans[0].children).toEqual([]);
    bridge.adopt(finished("run", "1".repeat(16), spanId, traceId));
    const [run, ...others] = traces[0].rootSpans[0].children;
    expect(others).toEqual([]);
    expect(run.name).toBe("run");
    expect(run.children.map(({ name }) => name)).toEqual(["step"]);
  });

  test("never has them sent, in a test or outside of one", () => {
    const sent = jest.fn((_spans, done) => done({ code: 0 }));
    const seen: string[] = [];
    const exporter = new RemoteSpanExporter(
      { export: sent, shutdown: async () => {} },
      () => true,
      ({ name }) => seen.push(name),
    );
    const local = finished("local", "5".repeat(16));
    local.attributes[LOCAL_SPAN_ATTRIBUTE] = true;
    exporter.export([finished("mastra", "6".repeat(16)), local], () => {});
    expect(sent).not.toHaveBeenCalled();
    expect(seen).toEqual(["mastra"]);
  });
});

describe("OpenAI Agents, which don't trace in tests by default", () => {
  const PROVIDER = Symbol.for("openai.agents.core.traceProvider");
  const holder = globalThis as Record<symbol, any>;
  const load = () => {
    const provider = { setDisabled: jest.fn(), setProcessors: jest.fn() };
    const { setProcessors } = provider;
    holder[PROVIDER] = provider;
    return { provider: holder[PROVIDER], setProcessors };
  };
  class BatchTraceProcessor {}
  class Mine {}

  afterEach(() => {
    delete holder[PROVIDER];
    delete process.env.OPENAI_AGENTS_DISABLE_TRACING;
  });

  test("are traced, without beginning to send traces to OpenAI", () => {
    traceAgentsInTests();
    const { provider, setProcessors } = load();
    expect(provider.setDisabled).toHaveBeenCalledWith(false);
    const mine = new Mine();
    function setDefaultOpenAITracingExporter() {
      provider.setProcessors([new BatchTraceProcessor(), mine]);
    }
    setDefaultOpenAITracingExporter();
    expect(setProcessors).toHaveBeenLastCalledWith([mine]);
    // One that the user sets is kept.
    const theirs = [new BatchTraceProcessor()];
    provider.setProcessors(theirs);
    expect(setProcessors).toHaveBeenLastCalledWith(theirs);
  });

  test("aren't when they've been turned off", () => {
    process.env.OPENAI_AGENTS_DISABLE_TRACING = "1";
    traceAgentsInTests();
    expect(load().provider.setDisabled).not.toHaveBeenCalled();
  });
});
