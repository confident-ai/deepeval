import { AsyncLocalStorage } from "node:async_hooks";
import { traceManager } from "@/tracing";
import type { Trace } from "@/tracing/tracing";

interface TraceCaptureStore {
  traces: Trace[];
  capturing: boolean;
  unsubscribe?: () => void;
  endEvaluation?: () => void;
}

const STORE_KEY = "__deepeval_trace_capture__";

function store(): TraceCaptureStore {
  const g = globalThis as Record<string, unknown>;
  if (!g[STORE_KEY]) {
    g[STORE_KEY] = { traces: [], capturing: false } as TraceCaptureStore;
  }
  return g[STORE_KEY] as TraceCaptureStore;
}

export function beginTraceCapture(): void {
  const s = store();
  s.traces = [];
  s.capturing = true;
  s.unsubscribe?.();
  s.unsubscribe = traceManager.addTraceCaptureSink((trace: Trace) => {
    store().traces.push(trace);
  });
  // Integrations consult this to materialise spans in-process for local eval.
  s.endEvaluation?.();
  s.endEvaluation = traceManager.beginEvaluation();
}

export function endTraceCapture(): void {
  const s = store();
  s.capturing = false;
  s.traces = [];
  s.unsubscribe?.();
  s.unsubscribe = undefined;
  s.endEvaluation?.();
  s.endEvaluation = undefined;
  // Another test in this file can be in the middle of one.
  if (collecting.size === 0) traceManager.clearTraces();
}

export function isCapturingTraces(): boolean {
  return store().capturing;
}

export function getCapturedTraces(): Trace[] {
  return store().traces;
}

export function getLatestCapturedTrace(): Trace | undefined {
  const { traces } = store();
  return traces[traces.length - 1];
}

/** The calls to `collectTracesFrom()` that haven't finished. */
const collecting = new Set<object>();
const collector = new AsyncLocalStorage<object>();

/**
 * Run `fn` and return the traces it produced. Several can run at once, as in
 * `Promise.all` or `test.concurrent`, and each only gets its own.
 */
export async function collectTracesFrom<T>(
  fn: () => T | Promise<T>,
): Promise<{ result: T; traces: Trace[] }> {
  const id = {};
  const traces: Trace[] = [];
  const unsubscribe = traceManager.addTraceCaptureSink((trace) => {
    const owner = collector.getStore();
    // Some libraries deliver a trace later, from outside of the call.
    if (!owner || owner === id || !collecting.has(owner)) traces.push(trace);
  });
  const endEvaluation = traceManager.beginEvaluation();
  collecting.add(id);
  try {
    const result = await collector.run(id, async () => fn());
    await traceManager.awaitSettled();
    return { result, traces };
  } finally {
    collecting.delete(id);
    unsubscribe();
    endEvaluation();
    // The returned Trace objects stay valid.
    if (!isCapturingTraces() && collecting.size === 0)
      traceManager.clearTraces();
  }
}
