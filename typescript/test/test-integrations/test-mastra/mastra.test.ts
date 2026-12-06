import * as path from "path";
import { expect } from "@jest/globals";
import { BenchEvalExporter } from "@/integrations/mastra";
import { traceManager } from "@/tracing/tracing";
import { Environment } from "@/tracing/utils";
import { asEvaluation, generateTraceJson, assertTraceJson } from "../utils";

import { runSimpleApp } from "./apps/mastra-simple-app";
import { runToolApp, runToolAppWithTracing } from "./apps/mastra-tool-app";
import { runMultiToolApp } from "./apps/mastra-multi-tool-app";

const FIXTURES_DIR = path.join(__dirname, "fixtures");
const GENERATE_SCHEMAS = process.env.GENERATE_SCHEMAS === "true";

const settleTraces = async (timeoutMs = 15000): Promise<void> => {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (
      traceManager.getActiveSpans().size === 0 &&
      traceManager.getAllTraces().length > 0
    ) {
      return;
    }
    await new Promise((r) => setTimeout(r, 50));
  }
};

const traceTest = async (
  schemaName: string,
  executeFn: () => Promise<void>,
) => {
  const jsonPath = path.join(FIXTURES_DIR, schemaName);
  if (GENERATE_SCHEMAS) {
    await generateTraceJson(jsonPath, executeFn);
  } else {
    await assertTraceJson(jsonPath, executeFn);
  }
};

describe("Mastra Integration Tests", () => {
  beforeEach(() => {
    traceManager.clearTraces();
    traceManager.configure({
      environment: Environment.TESTING,
      tracingEnabled: true,
    });
  });

  test("Should capture simple agent trace", async () => {
    await traceTest("mastra_simple_schema.json", async () => {
      const exporter = new BenchEvalExporter({
        name: "mastra-simple-test",
        tags: ["mastra", "simple"],
        metadata: { test_type: "simple" },
        threadId: "simple-123",
        userId: "test-user",
      });

      await runSimpleApp(exporter, "Say hello in one short sentence.");
      await settleTraces();
    });
  }, 60000);

  test("Should capture single tool agent trace", async () => {
    await traceTest("mastra_tool_schema.json", async () => {
      const exporter = new BenchEvalExporter({
        name: "mastra-tool-test",
        tags: ["mastra", "tool"],
      });

      await runToolApp(
        exporter,
        "Use the get_weather tool to get the weather in San Francisco.",
      );
      await settleTraces();
    });
  }, 60000);

  test("Should capture multi-tool agent trace", async () => {
    await traceTest("mastra_multi_tool_schema.json", async () => {
      const exporter = new BenchEvalExporter({
        name: "mastra-multi-tool-test",
        tags: ["mastra", "multi-tool"],
      });

      await runMultiToolApp(
        exporter,
        "What is the weather in Tokyo, and what is 125 * 5?",
      );
      await settleTraces();
    });
  }, 60000);

  test("Should capture agent trace with full BenchEval attributes and metric collections", async () => {
    await traceTest("mastra_full_attributes_schema.json", async () => {
      const exporter = new BenchEvalExporter({
        name: "Mastra Full Attributes Trace",
        threadId: "thread-xyz-789",
        userId: "user-alpha-123",
        tags: ["mastra", "integration-test", "full-attributes"],
        metadata: { deployment: "test-env", runner: "jest" },
        metricCollection: "root-trace-evals",
        llmMetricCollection: "llm-evals",
        agentMetricCollection: "agent-evals",
        toolMetricCollectionMap: { get_weather: "weather-tool-evals" },
      });

      await runToolApp(
        exporter,
        "Use the get_weather tool to get the weather in London.",
      );
      await settleTraces();
    });
  }, 60000);

  // Value assertions (not a fixture): per-request context via tracingOptions
  // must override the exporter's static config defaults.
  test("Should apply per-request tracing context over config defaults", async () => {
    traceManager.clearTraces();

    const exporter = new BenchEvalExporter({
      // config defaults that per-request values should override
      threadId: "config-thread",
      userId: "config-user",
      tags: ["config-tag"],
    });

    await asEvaluation(async () => {
      await runToolAppWithTracing(
        exporter,
        "Use the get_weather tool to get the weather in Tokyo.",
        {
          metadata: {
            threadId: "thread-123",
            userId: "user-xyz",
            testCaseId: "tc-1",
            turnId: "turn-1",
            team: "growth",
          },
          tags: ["req-tag"],
        },
      );
      await settleTraces();
    });

    const trace = traceManager.getAllTraces()[0];
    expect(trace).toBeDefined();
    expect(trace.threadId).toBe("thread-123");
    expect(trace.tags).toEqual(["req-tag"]);
    // Deprecated platform settings: dropped, and not kept as metadata.
    expect(trace).not.toHaveProperty("userId");
    expect(trace.metadata).not.toHaveProperty("userId");
    expect(trace).not.toHaveProperty("testCaseId");
    expect(trace).not.toHaveProperty("turnId");
    expect(trace.metadata).not.toHaveProperty("testCaseId");
    expect(trace.metadata).not.toHaveProperty("turnId");
    expect(trace.metadata?.team).toBe("growth");
  }, 60000);
});
