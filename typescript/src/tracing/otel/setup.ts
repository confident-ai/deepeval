/**
 * Run confident-trace as deepeval's tracing engine.
 *
 * deepeval starts confident-trace itself. `DeepEvalSpanBridge` collects the
 * spans of traces deepeval consumes in-process, and confident-trace exports
 * the rest to Confident AI over OTLP under deepeval's API key.
 */

import * as fs from "fs";
import * as path from "path";
import { pathToFileURL } from "url";
import {
  context as otelContext,
  createContextKey,
  ProxyTracerProvider,
  trace as otelTrace,
} from "@opentelemetry/api";
import type { Context, Span as OtelSpan } from "@opentelemetry/api";
import { OTLPTraceExporter } from "@opentelemetry/exporter-trace-otlp-proto";
import type {
  ReadableSpan,
  Span,
  SpanExporter,
  SpanProcessor,
} from "@opentelemetry/sdk-trace-base";
import {
  type ExportResult,
  ExportResultCode,
  suppressTracing,
} from "@opentelemetry/core";

import { getSettings } from "@/config/settings";
import { DEEPEVAL_GLOBAL_TRACER_PROVIDER } from "@/constants";
import { envBool } from "@/env-flags";
import type { LLMTestCase } from "@/test-case";
import { ConfidentAttr } from "@/tracing/attributes";
import { type StagedValues, withStaged } from "@/tracing/pending-context";
import { type BaseSpan, traceManager } from "@/tracing/tracing";
import { isTraceInternalEnabled, tracingEnabled } from "@/tracing/utils";
import {
  DeepEvalSpanBridge,
  OBSERVE_SCOPE,
  RemoteSpanExporter,
  dropFromExport,
  traceFieldAttributes,
} from "@/tracing/otel/bridge";
import { type ExportedScope, otelHooks } from "@/tracing/otel/hooks";

type ConfidentTraceModule = typeof import("confident-trace");

export const INSTALL_HINT =
  "confident-trace is not installed. Install it with `npm install confident-trace` (Node.js 22+).";

// Above confident-trace's 16 KiB default so evaluated content such as
// retrieval context survives capture, while OTLP batches stay small.
const MAX_CONTENT_BYTES = 64 * 1024;

let started:
  | {
      module: ConfidentTraceModule;
      runtime: ReturnType<ConfidentTraceModule["init"]>;
      bridge: DeepEvalSpanBridge;
    }
  | undefined;

/**
 * Whether confident-trace registers its provider as the global one, so other
 * OpenTelemetry spans are traced too. Off unless
 * `DEEPEVAL_GLOBAL_TRACER_PROVIDER` is true, so the application's own
 * OpenTelemetry setup is never rejected.
 */
export function sharesGlobalProvider(): boolean {
  return envBool(DEEPEVAL_GLOBAL_TRACER_PROVIDER) === true;
}

/**
 * Register confident-trace's provider as the global one unless the application
 * registered its own, for integrations whose spans come from there.
 */
export function useGlobalProvider(): void {
  // The global provider is always a proxy; a registered one is its delegate.
  const global = otelTrace.getTracerProvider();
  if (
    started?.runtime.active &&
    global instanceof ProxyTracerProvider &&
    global.getDelegate() === NO_PROVIDER
  )
    otelTrace.setGlobalTracerProvider(started.runtime.provider);
}

// What a proxy delegates to before a provider is registered.
const NO_PROVIDER = new ProxyTracerProvider().getDelegate();

let automatic = false;

/**
 * Not Mastra or LiveKit: confident-trace exports those through a pipeline of its
 * own, which would send them to Confident AI without anyone having asked, and
 * stops deepeval's Mastra integration from collecting anything.
 */
const TRACED_AUTOMATICALLY = [
  "anthropic",
  "google-genai",
  "langchain",
  "langgraph",
  "openai",
  "openai-agents",
  "openrouter",
  "portkey",
  "vercel-ai",
] as const;

/**
 * Trace the libraries above, with no integration set up. The
 * libraries have to load after {@link automaticTracingHook}, and this has to run
 * before anything else starts confident-trace.
 */
export function startAutomaticTracing(): void {
  // A worker that Vitest reuses runs this again for each test file.
  if (automatic || !tracesAutomatically()) return;
  automatic = !started && ensureConfidentTrace({ automatic: true });
  // Some libraries deliver their spans after the call returns.
  if (automatic)
    traceManager.addSettleHook(async () => {
      await flushConfidentTrace(SETTLE_TIMEOUT_MS);
    });
}

const SETTLE_TIMEOUT_MS = 5_000;

export function isTracingAutomatically(): boolean {
  return automatic;
}

export function tracesAutomatically(): boolean {
  return getSettings().DEEPEVAL_AUTO_TRACE;
}

/** The module to `--import` into a process whose libraries are to be traced. */
export function automaticTracingHook(): string | undefined {
  try {
    // Beside the main entry: only `import` can resolve the subpath itself.
    const entry = path.dirname(require.resolve("confident-trace"));
    const hook = path.join(entry, "register.mjs");
    return fs.existsSync(hook) ? pathToFileURL(hook).href : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Run `fn` without automatic tracing, for the calls a metric makes to its judge.
 * They'd otherwise be traced as if the app under test had made them.
 */
export function withoutAutomaticTracing<T>(fn: () => T): T {
  if (!automatic || isTraceInternalEnabled()) return fn();
  return otelContext.with(suppressTracing(otelContext.active()), fn);
}

/** The confident-trace package, which deepeval's integrations need. */
export function confidentTrace(): ConfidentTraceModule {
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    return require("confident-trace") as ConfidentTraceModule;
  } catch (error) {
    throw new Error(INSTALL_HINT, { cause: error });
  }
}

/** A confident-trace subpath, such as `confident-trace/openai`. */
export function confidentTraceModule<T>(subpath: string): T {
  confidentTrace();
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  return require(`confident-trace/${subpath}`) as T;
}

/**
 * Start confident-trace once; returns whether it is running.
 *
 * Integrations attach confident-trace's manual adapters themselves, so no
 * automatic instrumentation or preload is needed. `exporter` replaces the
 * Confident AI exporter, and `automatic` traces {@link TRACED_AUTOMATICALLY}.
 * Both only apply to the call that starts it.
 */
export function ensureConfidentTrace(
  options: { exporter?: SpanExporter; automatic?: boolean } = {},
): boolean {
  if (started) return started.runtime.active;
  const module = confidentTrace();
  const bridge = new DeepEvalSpanBridge(() => automatic);
  const runtime = module.init({
    // Which libraries to trace can't be changed once it's running.
    instrumentations: options.automatic ? TRACED_AUTOMATICALLY : [],
    globalProvider: sharesGlobalProvider(),
    exporter: new RemoteSpanExporter(
      options.exporter ?? new ConfidentOtlpExporter(),
      () => automatic,
    ),
    spanProcessors: [new ScopeDefaults(), bridge],
    maxContentBytes: MAX_CONTENT_BYTES,
  });
  started = { module, runtime, bridge };
  if (!runtime.active) {
    console.warn(
      "[DeepEval] confident-trace couldn't start, so integrations won't trace. " +
        "Another OpenTelemetry tracer provider may already be registered; " +
        `unset ${DEEPEVAL_GLOBAL_TRACER_PROVIDER} to trace beside it.`,
    );
    return false;
  }
  otelHooks.collectedSpan = () => bridge.spanFor(otelTrace.getActiveSpan());
  otelHooks.collectedTrace = () => {
    const span = otelHooks.collectedSpan?.();
    return span ? traceManager.getTraceByUuid(span.traceUuid) : undefined;
  };
  otelHooks.updateExported = (scope, values) => {
    if (bridge.isExported(otelTrace.getActiveSpan()))
      sendExported(module, scope, values);
  };
  otelHooks.drop = dropExported;
  otelHooks.flush = (timeoutMillis) => runtime.flush(timeoutMillis);
  return true;
}

// The attributes integrations start their spans with, by the integration
// label confident-trace stamps or by instrumentation scope prefix.
const scopeDefaults: {
  integration?: string;
  scope?: string;
  attributes: Record<string, string | string[]>;
}[] = [];

/**
 * Start every span of an integration (by label) or instrumentation scope (by
 * prefix) with these trace fields and `attributes`.
 *
 * `updateCurrentTrace(...)` still overrides them.
 */
export function setTraceDefaults(
  match: { integration?: string; scope?: string },
  values: Record<string, unknown>,
  attributes: Record<string, string> = {},
): void {
  const index = scopeDefaults.findIndex(
    (entry) =>
      entry.integration === match.integration && entry.scope === match.scope,
  );
  if (index >= 0) scopeDefaults.splice(index, 1);
  scopeDefaults.push({
    ...match,
    attributes: { ...traceFieldAttributes(values), ...attributes },
  });
}

/**
 * Start an `observe` span under the current one, not made active, with
 * `staged` applied to the deepeval span it becomes.
 *
 * Returns nothing when confident-trace isn't running; the placeholder only
 * when deepeval collects the span.
 */
export function startObservedSpan(
  name: string,
  spanType: string,
  staged: StagedValues,
): { span: OtelSpan; placeholder?: BaseSpan } | undefined {
  if (!ensureConfidentTrace() || !started) return undefined;
  const { bridge, runtime } = started;
  // On confident-trace's provider, which isn't the global one unless
  // `DEEPEVAL_GLOBAL_TRACER_PROVIDER` is true.
  const span = withStaged(staged, () =>
    runtime.provider
      .getTracer(OBSERVE_SCOPE)
      .startSpan(name, { attributes: { [ConfidentAttr.SPAN_TYPE]: spanType } }),
  );
  return { span, placeholder: bridge.spanFor(span) };
}

// confident-trace's marker for a trace's entry, whose span takes the trace's
// own fields. OTel context keys are global symbols, so this is the same key.
const ENTRY_KEY = createContextKey("confident-trace.entry-operation");

/**
 * The active context with `span` active, and the trace's entry when no span
 * opened under it is yet, so a confident-trace span inside `observe` doesn't
 * claim the trace.
 */
export function observedContext(span: OtelSpan): Context {
  const active = otelContext.active();
  const ctx = otelTrace.setSpan(active, span);
  return active.getValue(ENTRY_KEY) ? ctx : ctx.setValue(ENTRY_KEY, { span });
}

/** Export span or trace `values` on `span`, if confident-trace exports it. */
export function exportOn(
  span: OtelSpan,
  scope: ExportedScope,
  values: Record<string, unknown>,
): void {
  otelContext.with(otelTrace.setSpan(otelContext.active(), span), () =>
    otelHooks.updateExported?.(scope, values),
  );
}

/** Whether `span` already carries `attribute`. */
export function carries(span: OtelSpan, attribute: string): boolean {
  const attributes = (
    span as unknown as { attributes?: Record<string, unknown> }
  ).attributes;
  return attributes?.[attribute] !== undefined;
}

/** Keep the active span, or its whole trace, out of the export. */
export function dropExported(wholeTrace: boolean): void {
  dropFromExport(otelTrace.getActiveSpan(), wholeTrace);
}

/** Run `fn` with trace fields every span that starts a trace in it exports. */
export function exportedTraceContext<T>(
  values: Record<string, unknown>,
  fn: () => T,
): T {
  if (!ensureConfidentTrace() || !started) return fn();
  const fields = exportable(values, EXPORTED_TRACE_FIELDS);
  if (Object.keys(fields).length === 0) return fn();
  try {
    return started.module.traceContext(fields, fn);
  } catch (error) {
    // confident-trace validates the fields before running `fn`.
    if (error instanceof TypeError) return fn();
    throw error;
  }
}

/** Stamps each span with its integration's defaults that it doesn't set. */
class ScopeDefaults implements SpanProcessor {
  onStart(span: Span, _parentContext: Context): void {
    if (scopeDefaults.length === 0) return;
    const scope = span.instrumentationScope?.name ?? "";
    const integration = span.attributes[ConfidentAttr.SPAN_INTEGRATION];
    for (const entry of scopeDefaults) {
      const matches = entry.integration
        ? entry.integration === integration
        : entry.scope !== undefined && scope.startsWith(entry.scope);
      if (!matches) continue;
      for (const [key, value] of Object.entries(entry.attributes)) {
        const current = span.attributes[key];
        // confident-trace names an integration's root after the span itself,
        // which a configured name replaces.
        const automatic =
          key === ConfidentAttr.TRACE_NAME && current === span.name;
        if (current === undefined || automatic) span.setAttribute(key, value);
      }
    }
  }
  onEnd(_span: ReadableSpan): void {}
  async forceFlush(): Promise<void> {}
  async shutdown(): Promise<void> {}
}

const CONTENT_FIELDS = [
  "name",
  "input",
  "output",
  "metadata",
  "retrievalContext",
  "context",
  "expectedOutput",
  "toolsCalled",
  "expectedTools",
];
const EXPORTED_SPAN_FIELDS = [
  ...CONTENT_FIELDS,
  "model",
  "provider",
  "inputTokenCount",
  "outputTokenCount",
  "costPerInputToken",
  "costPerOutputToken",
];
const EXPORTED_TRACE_FIELDS = [...CONTENT_FIELDS, "tags", "threadId"];
const TOOL_FIELDS = ["toolsCalled", "expectedTools"];
const COUNT_FIELDS = ["inputTokenCount", "outputTokenCount"];

// Span fields the platform reads under deepeval's own attributes, which
// confident-trace has none for.
const PLATFORM_SPAN_ATTRIBUTES: Record<string, string> = {
  availableTools: ConfidentAttr.AGENT_AVAILABLE_TOOLS,
  agentHandoffs: ConfidentAttr.AGENT_AGENT_HANDOFFS,
  description: ConfidentAttr.TOOL_DESCRIPTION,
  embedder: ConfidentAttr.RETRIEVER_EMBEDDER,
  topK: ConfidentAttr.RETRIEVER_TOP_K,
  chunkSize: ConfidentAttr.RETRIEVER_CHUNK_SIZE,
  integration: ConfidentAttr.SPAN_INTEGRATION,
};

/** `values` as confident-trace takes them, limited to `accepted`. */
function exportable(
  values: Record<string, any>,
  accepted: string[],
): Record<string, any> {
  const { testCase, ...rest } = values as { testCase?: LLMTestCase };
  const unpacked: Record<string, any> = testCase
    ? {
        input: testCase.input,
        output: testCase.actualOutput,
        expectedOutput: testCase.expectedOutput,
        retrievalContext: testCase.retrievalContext,
        context: testCase.context,
        toolsCalled: testCase.toolsCalled,
        expectedTools: testCase.expectedTools,
      }
    : {};
  const fields: Record<string, any> = {};
  for (const [key, value] of Object.entries({ ...unpacked, ...rest })) {
    if (value === undefined || value === null || !accepted.includes(key))
      continue;
    if (TOOL_FIELDS.includes(key))
      // Plain objects, since confident-trace doesn't serialize class instances.
      fields[key] = (value as unknown[]).map((call) =>
        JSON.parse(JSON.stringify(call)),
      );
    else if (COUNT_FIELDS.includes(key))
      fields[key] = Math.trunc(Number(value));
    else fields[key] = value;
  }
  return fields;
}

function platformSpanAttributes(
  values: Record<string, any>,
): Record<string, string | number | string[]> {
  const attributes: Record<string, string | number | string[]> = {};
  for (const [key, attribute] of Object.entries(PLATFORM_SPAN_ATTRIBUTES)) {
    const value = values[key];
    if (Array.isArray(value)) attributes[attribute] = value.map(String);
    else if (typeof value === "string" || Number.isFinite(value))
      attributes[attribute] = value;
  }
  return attributes;
}

/** Pass an update to confident-trace for the exported span or trace. */
function sendExported(
  module: ConfidentTraceModule,
  scope: ExportedScope,
  values: Record<string, any>,
): void {
  const span = otelTrace.getActiveSpan();
  if (!span) return;
  const fields = exportable(
    values,
    scope === "span" ? EXPORTED_SPAN_FIELDS : EXPORTED_TRACE_FIELDS,
  );
  try {
    if (Object.keys(fields).length > 0) {
      if (scope === "span") module.updateSpan(fields);
      else module.updateTrace(fields);
    }
  } catch {
    // confident-trace rejects values it can't carry; user code goes on.
  }
  if (scope === "span") span.setAttributes(platformSpanAttributes(values));
}

/** Wait up to `timeoutMillis` for confident-trace to export its spans. */
export function flushConfidentTrace(timeoutMillis: number): Promise<boolean> {
  return otelHooks.flush?.(timeoutMillis) ?? Promise.resolve(true);
}

/** Stop confident-trace. Tests only: confident-trace can't start again. */
export async function shutdownConfidentTrace(): Promise<void> {
  await started?.runtime.shutdown();
}

/**
 * OTLP export to Confident AI under the API key resolved at export time.
 *
 * Resolving per export lets a key set after start-up take effect. Nothing is
 * sent while tracing is off or without a key.
 */
export class ConfidentOtlpExporter implements SpanExporter {
  private readonly exporters = new Map<string, SpanExporter>();

  export(
    spans: ReadableSpan[],
    resultCallback: (result: ExportResult) => void,
  ): void {
    if (!tracingEnabled() || !traceManager.exportEnabled)
      return resultCallback({ code: ExportResultCode.SUCCESS });
    const apiKey = traceManager.exportApiKey;
    if (!apiKey) return resultCallback({ code: ExportResultCode.SUCCESS });
    this.exporterFor(apiKey).export(spans, resultCallback);
  }

  async forceFlush(): Promise<void> {
    await Promise.all(
      [...this.exporters.values()].map((exporter) => exporter.forceFlush?.()),
    );
  }

  async shutdown(): Promise<void> {
    await Promise.all(
      [...this.exporters.values()].map((exporter) => exporter.shutdown()),
    );
    this.exporters.clear();
  }

  private exporterFor(apiKey: string): SpanExporter {
    let exporter = this.exporters.get(apiKey);
    if (!exporter) {
      const base = getSettings().CONFIDENT_OTEL_URL.replace(/\/+$/, "");
      exporter = new OTLPTraceExporter({
        url: `${base}/v1/traces`,
        headers: { "x-confident-api-key": apiKey },
      });
      this.exporters.set(apiKey, exporter);
    }
    return exporter;
  }
}
