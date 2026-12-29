import { SharedSteps } from "@/metrics/g-eval/shared-steps";
import { ZodType } from "zod";
import { BaseMetricCore } from "@/metrics/base-metrics";
import { DeepAcyclicGraph } from "@/metrics/dag/graph";
import { DeepEvalBaseLLM } from "@/models";
import { DeepEvalBaseEmbeddingModel } from "@/models/embeddings";
import { DeepEvalBaseSystemOneModel } from "@/models/system-one/base-system-one-model";
import { ToolCall } from "@/test-case/llm-test-case";

/** Functions that are called but never changed. */
const TEMPLATE_FIELDS = ["evaluationTemplate", "classificationTemplate"];

const isPlainObject = (value: object): value is Record<string, unknown> =>
  [Object.prototype, null].includes(Object.getPrototypeOf(value));

/** What a measure only reads, so copies can use the same one. */
const isShared = (value: object): boolean =>
  value instanceof DeepEvalBaseLLM ||
  value instanceof DeepEvalBaseEmbeddingModel ||
  value instanceof DeepEvalBaseSystemOneModel ||
  value instanceof DeepAcyclicGraph ||
  value instanceof SharedSteps ||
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
export const copyMetric = <T extends BaseMetricCore>(metric: T): T =>
  copyInstance(metric);

/** A copy that shares no state which {@link copyValue} knows how to copy. */
export function copyInstance<T extends object>(instance: T): T {
  const copy = Object.create(Object.getPrototypeOf(instance));
  const copies = new Map<object, unknown>([[instance, copy]]);
  for (const [field, value] of Object.entries(instance))
    copy[field] = TEMPLATE_FIELDS.includes(field)
      ? value
      : copyValue(value, copies);
  return copy;
}

/**
 * Whether a copy would be independent. Private `#fields` aren't copied, a
 * method written as an arrow function still writes to the metric it came from,
 * and an instance of an unknown class could keep state that can't be copied.
 */
export function canCopyInstance(instance: object): boolean {
  if (hasPrivateFields(instance)) return false;
  const seen = new Set<object>([instance]);
  return Object.entries(instance).every(
    ([field, value]) =>
      TEMPLATE_FIELDS.includes(field) || canCopyValue(value, seen),
  );
}

export const canCopyMetric = (metric: BaseMetricCore): boolean =>
  canCopyInstance(metric);

/** As written, and as TypeScript, Babel, SWC and esbuild rewrite them. */
const PRIVATE_FIELDS =
  /\bthis\.#|_classPrivateField|_class_private_|__private(Add|Get|Set|Method)\b/;

/** They stay behind when an instance is copied, and break its methods. */
function hasPrivateFields(instance: object): boolean {
  let prototype = Object.getPrototypeOf(instance);
  while (prototype && prototype !== Object.prototype) {
    const source = Function.prototype.toString.call(prototype.constructor);
    if (PRIVATE_FIELDS.test(source)) return true;
    prototype = Object.getPrototypeOf(prototype);
  }
  return false;
}

function canCopyValue(value: unknown, seen: Set<object>): boolean {
  if (typeof value === "function") return false;
  if (typeof value !== "object" || value === null || seen.has(value))
    return true;
  seen.add(value);
  if (value instanceof DeepAcyclicGraph)
    return childMetrics(value).every(canCopyInstance);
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
