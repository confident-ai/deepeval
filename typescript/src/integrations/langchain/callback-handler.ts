/**
 * bencheval's LangChain and LangGraph integration, built on confident-trace.
 *
 * `BenchEvalCallbackHandler` is confident-trace's LangChain handler, so it
 * traces every run it is passed to. It adds what only bencheval knows: the
 * trace's settings and metrics, and the metrics a model's `metadata` names. The
 * run you invoke is an agent span, which `nextAgentSpan(...)` lands on.
 */

import type { BaseMetric } from "@/metrics/base-metrics";
import { recordTracingIntegration } from "@/telemetry";
import { Integration } from "@/tracing/integrations";
import {
  type PendingPayload,
  type StagedValues,
  withStaged,
} from "@/tracing/pending-context";
import {
  confidentTraceModule,
  ensureConfidentTrace,
} from "@/tracing/otel/setup";

type LangChainAdapter = typeof import("confident-trace/langchain");

const { ConfidentLangChainCallbackHandler } =
  confidentTraceModule<LangChainAdapter>("langchain");

export interface BenchEvalCallbackHandlerOptions {
  name?: string;
  tags?: string[];
  metadata?: Record<string, any>;
  threadId?: string;
  /** @deprecated Ignored: a Confident AI platform setting. Don't build on it. */
  userId?: string;
  /** @deprecated Ignored: a Confident AI platform setting. Don't build on it. */
  testCaseId?: string;
  /** @deprecated Ignored: a Confident AI platform setting. Don't build on it. */
  turnId?: string;
  metrics?: BaseMetric[];
  /** @deprecated Ignored: a Confident AI platform setting. Don't build on it. */
  metricCollection?: string;
}

function field(metadata: unknown, key: string): any {
  return metadata && typeof metadata === "object"
    ? (metadata as Record<string, unknown>)[key]
    : undefined;
}

/** What a model's `metadata` stages for its LLM span. */
function llmFields(metadata: unknown): PendingPayload {
  return { metrics: field(metadata, "metrics") };
}

export class BenchEvalCallbackHandler extends ConfidentLangChainCallbackHandler {
  constructor(options: BenchEvalCallbackHandlerOptions = {}) {
    ensureConfidentTrace();
    super({ rootSpanType: "agent" });
    recordTracingIntegration(Integration.LANGCHAIN);
    const {
      userId: _userId,
      testCaseId: _testCaseId,
      turnId: _turnId,
      metricCollection: _metricCollection,
      ...trace
    }: PendingPayload = options;
    // confident-trace opens each run's span synchronously in its handler, so
    // what is staged around the call reaches that span.
    const staged = <A extends unknown[]>(
      start: (...args: A) => void,
      values: (args: A) => StagedValues,
    ) => {
      return (...args: A): void => {
        const parentRunId = args[3];
        withStaged({ ...values(args), ...(parentRunId ? {} : { trace }) }, () =>
          start(...args),
        );
      };
    };
    this.handleChainStart = staged(this.handleChainStart, () => ({}));
    this.handleToolStart = staged(this.handleToolStart, () => ({}));
    this.handleLLMStart = staged(this.handleLLMStart, (args) => ({
      span: llmFields(args[6]),
      spanKind: "llm",
    }));
    this.handleChatModelStart = staged(this.handleChatModelStart, (args) => ({
      span: llmFields(args[6]),
      spanKind: "llm",
    }));
    this.handleRetrieverStart = staged(this.handleRetrieverStart, (args) => ({
      span: { embedder: field(args[5], "ls_embedding_provider") },
      spanKind: "retriever",
    }));
  }
}
