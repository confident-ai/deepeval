import { ZodType } from "zod";
import { BaseMetricCore } from "@/metrics/base-metrics";
import { DeepAcyclicGraph } from "@/metrics/dag/graph";
import { DeepEvalBaseLLM } from "@/models";
import { DeepEvalBaseSystemOneModel } from "@/models/system-one/base-system-one-model";
import { ToolCall } from "@/test-case/llm-test-case";

/** Functions the metric calls but never changes. */
const TEMPLATE_FIELD = "evaluationTemplate";

const isPlainObject = (value: object): value is Record<string, unknown> =>
  [Object.prototype, null].includes(Object.getPrototypeOf(value));

/** What a measure only reads, so copies can use the same one. */
const isShared = (value: object): boolean =>
  value instanceof DeepEvalBaseLLM ||
  value instanceof DeepEvalBaseSystemOneModel ||
  value instanceof DeepAcyclicGraph ||
  value instanceof ZodType ||
  value instanceof ToolCall;

/** Copies what a measure could write to. `copies` keeps shared values shared. */
function copyValue(value: unknown, copies: Map<object, unknown>): unknown {
  if (typeof value !== "object" || value === null || isShared(value))
    return value;
  if (copies.has(value)) return copies.get(value);
  const keep = <T>(copy: T): T => {
    copies.set(value, copy);
    return copy;
  };
  if (value instanceof RegExp) return keep(new RegExp(value));
  if (value instanceof Date) return keep(new Date(value));
  if (Array.isArray(value)) {
    const copy = keep<unknown[]>([]);
    for (const item of value) copy.push(copyValue(item, copies));
    return copy;
  }
  if (value instanceof Map) {
    const copy = keep(new Map());
    for (const [key, item] of value)
      copy.set(copyValue(key, copies), copyValue(item, copies));
    return copy;
  }
  if (value instanceof Set) {
    const copy = keep(new Set());
    for (const item of value) copy.add(copyValue(item, copies));
    return copy;
  }
  if (!isPlainObject(value)) return value;
  const copy = keep(Object.create(Object.getPrototypeOf(value)));
  for (const [key, item] of Object.entries(value))
    copy[key] = copyValue(item, copies);
  return copy;
}

/**
 * A metric keeps its results on itself, so each test case evaluated at the same
 * time needs its own. Mirrors Python's `copy_metrics`, which can rebuild a
 * metric from its constructor's signature.
 */
export function copyMetric<T extends BaseMetricCore>(metric: T): T {
  const copy = Object.create(Object.getPrototypeOf(metric));
  const copies = new Map<object, unknown>([[metric, copy]]);
  for (const [field, value] of Object.entries(metric))
    copy[field] = field === TEMPLATE_FIELD ? value : copyValue(value, copies);
  return copy;
}

/**
 * Whether a copy would be independent. Private `#fields` aren't copied, a
 * method written as an arrow function still writes to the metric it came from,
 * and an instance of an unknown class could keep state that can't be copied.
 */
export function canCopyMetric(metric: BaseMetricCore): boolean {
  let prototype = Object.getPrototypeOf(metric);
  while (prototype && prototype !== BaseMetricCore.prototype) {
    const source = Function.prototype.toString.call(prototype.constructor);
    if (/\bthis\.#|__classPrivateField/.test(source)) return false;
    prototype = Object.getPrototypeOf(prototype);
  }
  const seen = new Set<object>([metric]);
  return Object.entries(metric).every(
    ([field, value]) => field === TEMPLATE_FIELD || canCopyValue(value, seen),
  );
}

function canCopyValue(value: unknown, seen: Set<object>): boolean {
  if (typeof value === "function") return false;
  if (typeof value !== "object" || value === null || seen.has(value))
    return true;
  seen.add(value);
  if (value instanceof DeepAcyclicGraph)
    return childMetrics(value).every(canCopyMetric);
  if (isShared(value) || value instanceof RegExp || value instanceof Date)
    return true;
  if (Array.isArray(value) || value instanceof Set)
    return [...value].every((item) => canCopyValue(item, seen));
  if (value instanceof Map)
    return [...value].flat().every((item) => canCopyValue(item, seen));
  return (
    isPlainObject(value) &&
    Object.values(value).every((item) => canCopyValue(item, seen))
  );
}

/** The metrics a graph's verdicts run, each on a copy of its own. */
function childMetrics(graph: DeepAcyclicGraph): BaseMetricCore[] {
  const found: BaseMetricCore[] = [];
  const seen = new Set<unknown>();
  const visit = (value: unknown): void => {
    if (typeof value !== "object" || value === null || seen.has(value)) return;
    seen.add(value);
    if (value instanceof BaseMetricCore) found.push(value);
    else if (!isShared(value) || value === graph)
      Object.values(value).forEach(visit);
  };
  visit(graph);
  return found;
}
