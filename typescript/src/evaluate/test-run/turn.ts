import { collectTracesFrom } from "@/evaluate/test-run/trace-scope";
import {
  isDerived,
  observe,
  observedSpans,
  SpanType,
  TURN_SPAN,
  type BaseSpan,
  type Trace,
} from "@/tracing/tracing";

/**
 * Run `fn` and collect what it did as one trace.
 *
 * An agent traced automatically has no span of its own, so each model call it
 * makes would start a trace, and only the last would be judged. A span around
 * the turn holds them together, as Python's pytest plugin does.
 */
export async function collectTurn<T>(
  fn: () => T | Promise<T>,
  input?: string,
): Promise<{ result: T; traces: Trace[] }> {
  const { result, traces } = await collectTracesFrom(
    observe({ name: TURN_SPAN, type: SpanType.AGENT, fn: async () => fn() }),
  );
  return {
    result,
    traces: traces.filter((trace) => unwrapTurn(trace, input, result)),
  };
}

/** Returns false for a turn that nothing was traced in. */
export function unwrapTurn(
  trace: Trace,
  input: unknown,
  result: unknown,
): boolean {
  const [turn] = trace.rootSpans;
  // Something the turn started that isn't under it, such as detached work.
  if (trace.rootSpans.length !== 1 || turn.name !== TURN_SPAN) return true;
  const children = turn.children ?? [];
  if (children.length === 0) return false;

  // Our span takes no arguments, so what it gave the trace says nothing.
  const hasOwnInput = trace.input !== turn.input;

  // The app's own outermost span describes the turn better than ours. A lone
  // model call doesn't, unless the app returned nothing to judge instead.
  const [only] = children;
  if (
    children.length === 1 &&
    (only.type !== SpanType.LLM || result === undefined)
  ) {
    only.parentUuid = undefined;
    trace.rootSpans = [only];
    if (trace.name === TURN_SPAN) trace.name = only.name;
    if (observedSpans.has(only)) {
      // Its own input and output, over what was guessed from its model calls.
      if (isDerived(trace, "input")) trace.input = only.input;
      const isOurs =
        trace.output === undefined ||
        trace.output === turn.output ||
        isDerived(trace, "output");
      if (isOurs && only.output !== undefined) trace.output = only.output;
    } else if (typeof result === "string" && isDerived(trace, "output")) {
      // What the app returned, over what was guessed from its model calls.
      trace.output = result;
    }
    if (!hasOwnInput) trace.input = only.input ?? input;
    return true;
  }

  // Until the agent returned, its last model call was the best guess at its
  // answer. Anything else was set by the user, and stays.
  if (typeof result === "string" && hasOutput(children, trace.output))
    trace.output = result;

  turn.name = "Agent";
  if (trace.name === TURN_SPAN) trace.name = turn.name;
  turn.input = input;
  if (!hasOwnInput) trace.input = input;
  if (result === undefined)
    turn.output = children
      .filter((child) => child.output != null)
      .at(-1)?.output;
  return true;
}

function hasOutput(spans: BaseSpan[], output: unknown): boolean {
  return spans.some(
    (span) => span.output === output || hasOutput(span.children ?? [], output),
  );
}
