import { config } from "dotenv";
import { InMemorySpanExporter } from "@opentelemetry/sdk-trace-base";

import {
  getCurrentSpan,
  LlmSpan,
  observe,
  RetrieverSpan,
  traceManager,
  updateCurrentSpan,
  updateCurrentTrace,
  updateLlmSpan,
  updateRetrieverSpan,
  SpanType,
  TraceSpanStatus,
} from "@/tracing/tracing";
import { TraceSpanApiStatus } from "@/tracing/api";
import { LLMTestCase } from "@/test-case";
import { Environment } from "@/tracing/utils";
import {
  confidentTrace,
  ensureConfidentTrace,
  flushConfidentTrace,
} from "@/tracing/otel/setup";
import { setTracingContext } from "@/tracing/trace-context";

config();
process.env.CONFIDENT_TRACE_VERBOSE = "YES";

// confident-trace exports `observe` spans; here, into memory.
const exported = new InMemorySpanExporter();
ensureConfidentTrace({ exporter: exported });

describe("Tracing Module", () => {
  beforeEach(() => {
    traceManager.clearTraces();
    traceManager.configure({
      environment: Environment.TESTING,
      samplingRate: 1,
      mask: (data) => data,
    });
  });

  test("Should create a trace with root span", async () => {
    const testFunction = observe({
      type: "CUSTOM",
      name: "testFunction",
      fn: async () => "test result",
    });
    const result = await testFunction();

    expect(result).toBe("test result");
    expect(traceManager.getAllTraces().length).toBeGreaterThan(0);
  });

  test("Should handle nested spans correctly", async () => {
    const innerFunction = observe({
      type: SpanType.RETRIEVER,
      name: "innerFunction",
      fn: async () => {
        updateCurrentSpan({
          input: "test input",
          output: "test output",
          retrievalContext: ["context1", "context2"],
        });
        return "inner result";
      },
    });
    const outerFunction = observe({
      type: SpanType.LLM,
      model: "test-model",
      name: "outerFunction",
      fn: async () => {
        const result = await innerFunction();
        return `outer result: ${result}`;
      },
    });
    const result = await outerFunction();

    expect(result).toBe("outer result: inner result");
  });

  test("Should track LLM span with attributes", async () => {
    const llmFunction = observe({
      type: SpanType.LLM,
      model: "gpt-5-nano",
      name: "llmFunction",
      fn: async (prompt: string) => {
        const response = `Response to: ${prompt}`;
        updateLlmSpan({
          inputTokenCount: 10,
          outputTokenCount: 20,
        });
        const span = getCurrentSpan();
        expect(span?.type).toBe(SpanType.LLM);
        expect((span as LlmSpan).inputTokenCount).toBe(10);
        expect((span as LlmSpan).outputTokenCount).toBe(20);
        return response;
      },
    });
    const result = await llmFunction("Test prompt");

    expect(result).toBe("Response to: Test prompt");
  });

  test("Should ignore updateLlmSpan on a non-LLM span", async () => {
    const agentFunction = observe({
      type: SpanType.AGENT,
      name: "agentFunction",
      availableTools: ["tool1"],
      fn: async () => {
        updateLlmSpan({
          model: "gpt-5-nano",
          inputTokenCount: 10,
          outputTokenCount: 20,
        });
        const span = getCurrentSpan();
        expect(span?.type).toBe(SpanType.AGENT);
        expect(span).not.toHaveProperty("model");
        expect(span).not.toHaveProperty("inputTokenCount");
        expect(span).not.toHaveProperty("outputTokenCount");
        return "ok";
      },
    });

    await expect(agentFunction()).resolves.toBe("ok");
  });

  // test("Should track tool span with ToolCall attributes", async () => {
  //   const toolFunction = observe({
  //     type: SpanType.TOOL,
  //     name: "toolFunction",
  //     fn: async (query: string) => {
  //       const resultData = `Result for: ${query}`;
  //       const toolCall = new ToolCall({
  //         name: "toolFunction",
  //         inputParameters: { query },
  //         output: resultData,
  //       });
  //       updateCurrentSpan({
  //         toolsCalled: [toolCall],
  //         input: query,
  //         output: resultData,
  //         expectedTools: [toolCall],
  //       });

  //       const currentSpan = getCurrentSpan();
  //       return {
  //         data: resultData,
  //         toolsCalled: currentSpan?.toolsCalled?.[0],
  //         expectedToolCall: currentSpan?.expectedTools?.[0],
  //       };
  //     },
  //   });

  //   const result = await toolFunction("test query");
  //   const currentSpan = getCurrentSpan();
  //   const expectedToolCall = new ToolCall({
  //     name: "toolFunction",
  //     inputParameters: {
  //       query: "test query",
  //     },
  //     output: "Result for: test query",
  //   });

  //   expect(result).toEqual({
  //     data: "Result for: test query",
  //     toolsCalled: expectedToolCall,
  //     expectedToolCall: expectedToolCall,
  //   });

  //   expect(currentSpan?.toolsCalled?.[0]).toEqual(expectedToolCall);
  //   expect(currentSpan?.expectedTools?.[0]).toEqual(expectedToolCall);
  // });

  test("Should track retriever span with attributes", async () => {
    const retrieverFunction = observe({
      type: SpanType.RETRIEVER,
      name: "retrieverFunction",
      fn: async (query: string) => {
        const docs = ["Doc 1", "Doc 2", query];
        updateRetrieverSpan({
          embedder: "test-embedder",
          topK: 8,
          chunkSize: 10,
        });
        const span = getCurrentSpan();
        expect(span?.type).toBe(SpanType.RETRIEVER);
        expect((span as RetrieverSpan).embedder).toBe("test-embedder");
        expect((span as RetrieverSpan).topK).toBe(8);
        expect((span as RetrieverSpan).chunkSize).toBe(10);
        return docs;
      },
    });
    const result = await retrieverFunction("test query");

    expect(result).toEqual(["Doc 1", "Doc 2", "test query"]);
  });

  test("Should ignore updateRetrieverSpan on a non-retriever span", async () => {
    const agentFunction = observe({
      type: SpanType.AGENT,
      name: "agentFunction",
      availableTools: ["tool1"],
      fn: async () => {
        updateRetrieverSpan({
          embedder: "test-embedder",
          topK: 8,
          chunkSize: 10,
        });
        const span = getCurrentSpan();
        expect(span?.type).toBe(SpanType.AGENT);
        expect(span).not.toHaveProperty("embedder");
        expect(span).not.toHaveProperty("topK");
        expect(span).not.toHaveProperty("chunkSize");
        return "ok";
      },
    });

    await expect(agentFunction()).resolves.toBe("ok");
  });

  test("Should track agent span with attributes", async () => {
    const agentFunction = observe({
      type: SpanType.AGENT,
      name: "agentFunction",
      availableTools: ["tool1", "tool2"],
      fn: async (query: string) => {
        const response = `Agent response to: ${query}`;
        updateCurrentSpan({
          input: query,
          output: response,
          testCase: new LLMTestCase({
            input: query,
            actualOutput: response,
          }),
        });
        return response;
      },
    });
    const result = await agentFunction("test query");

    expect(result).toBe("Agent response to: test query");
  });

  test("Should silently drop trace when drop is true", async () => {
    const testFunction = observe({
      type: "CUSTOM",
      name: "droppedFunction",
      fn: async () => {
        updateCurrentTrace({ drop: true });
        return "result";
      },
    });
    await testFunction();

    const traces = traceManager.getAllTraces();
    expect(traces.length).toBeGreaterThan(0);
    const trace = traces[traces.length - 1];
    expect(trace.drop).toBe(true);

    await flushConfidentTrace(5000);
    expect(exported.getFinishedSpans().map((span) => span.name)).not.toContain(
      "droppedFunction",
    );
  });

  test("Should mark trace ERRORED when error propagates to root observe (uncaught)", async () => {
    const innerFunction = observe({
      type: SpanType.TOOL,
      name: "innerThrows",
      fn: async () => {
        throw new Error("inner failure");
      },
    });
    const outerFunction = observe({
      type: SpanType.AGENT,
      name: "outerUncaught",
      fn: async () => {
        return await innerFunction();
      },
    });

    await expect(outerFunction()).rejects.toThrow("inner failure");

    const traces = traceManager.getAllTraces();
    expect(traces.length).toBeGreaterThan(0);
    const trace = traces[traces.length - 1];
    expect(trace.status).toBe(TraceSpanStatus.ERRORED);
    expect(trace.rootSpans[0].status).toBe(TraceSpanStatus.ERRORED);

    const traceApi = (traceManager as any).createTraceApi(trace);
    expect(traceApi.status).toBe(TraceSpanApiStatus.ERROR);
  });

  test("Should keep trace SUCCESS when child observe error is caught", async () => {
    const innerFunction = observe({
      type: SpanType.TOOL,
      name: "innerThrows",
      fn: async () => {
        throw new Error("inner failure");
      },
    });
    const outerFunction = observe({
      type: SpanType.AGENT,
      name: "outerCatches",
      fn: async () => {
        try {
          await innerFunction();
        } catch {
          return "recovered";
        }
      },
    });

    const result = await outerFunction();
    expect(result).toBe("recovered");

    const traces = traceManager.getAllTraces();
    expect(traces.length).toBeGreaterThan(0);
    const trace = traces[traces.length - 1];
    expect(trace.status).toBe(TraceSpanStatus.SUCCESS);
    expect(trace.rootSpans[0].status).toBe(TraceSpanStatus.SUCCESS);

    const erroredChild = trace.rootSpans[0].children.find(
      (child) => child.status === TraceSpanStatus.ERRORED,
    );
    expect(erroredChild).toBeDefined();
    expect(erroredChild?.error).toContain("inner failure");

    const traceApi = (traceManager as any).createTraceApi(trace);
    expect(traceApi.status).toBe(TraceSpanApiStatus.SUCCESS);
  });

  test("Should update trace with input and output", async () => {
    const testFunction = observe({
      type: "CUSTOM",
      name: "testFunction",
      fn: async (query: string) => {
        updateCurrentTrace({
          input: `trace input: ${query}`,
          output: `trace output for ${query}`,
          tags: ["tag1", "tag2"],
        });
        return "result";
      },
    });
    const QUERY = "SOME_QUERY";
    await testFunction(QUERY);
    const traces = traceManager.getAllTraces();

    expect(traces.length).toBeGreaterThan(0);
    expect(traces[0].input).toBe(`trace input: ${QUERY}`);
    expect(traces[0].output).toBe(`trace output for ${QUERY}`);
    expect(traces[0].tags).toEqual(["tag1", "tag2"]);
  });
  test("Should export observe traces through confident-trace", async () => {
    // Earlier tests' spans may still wait in the export batch.
    await flushConfidentTrace(5000);
    exported.reset();
    const { withSpan } = confidentTrace();
    const lookup = observe({
      type: SpanType.TOOL,
      name: "lookup",
      description: "Looks things up.",
      fn: async () => withSpan({ name: "inner", type: "tool" }, () => "sunny"),
    });
    const failing = observe({
      name: "failing",
      fn: async () => {
        throw new Error("boom");
      },
    });
    const agent = observe({
      type: SpanType.AGENT,
      name: "agent",
      availableTools: ["lookup"],
      fn: async () => {
        await failing().catch(() => undefined);
        return lookup();
      },
    });

    await setTracingContext({ name: "exported" }, () => agent());
    await flushConfidentTrace(5000);

    const spans = new Map(
      exported.getFinishedSpans().map((span) => [span.name, span]),
    );
    expect([...spans.keys()].sort()).toEqual(
      ["agent", "failing", "inner", "lookup"].sort(),
    );
    expect(spans.get("agent")?.attributes).toMatchObject({
      "confident.trace.name": "exported",
      "confident.agent.available_tools": ["lookup"],
    });
    expect(spans.get("lookup")?.attributes["confident.tool.description"]).toBe(
      "Looks things up.",
    );
    expect(spans.get("failing")?.status.message).toBe("boom");
    // The observe root, not the confident-trace span inside it, has the trace.
    expect(
      spans.get("inner")?.attributes["confident.trace.name"],
    ).toBeUndefined();
  });

  test("Should keep observe traces local during an evaluation", async () => {
    await flushConfidentTrace(5000);
    exported.reset();
    const release = traceManager.beginEvaluation();
    try {
      await observe({ name: "local", fn: async () => "done" })();
    } finally {
      release();
    }
    await flushConfidentTrace(5000);

    expect(exported.getFinishedSpans()).toHaveLength(0);
    const traces = traceManager.getAllTraces();
    expect(traces[traces.length - 1].rootSpans[0].name).toBe("local");
  });
});
