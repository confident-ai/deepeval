import { BaseMetricCore } from "@/metrics/base-metrics";

/**
 * A metric keeps its results on itself, so each test case evaluated at the same
 * time needs its own. Mirrors Python's `copy_metrics`, which can rebuild a
 * metric from its constructor's signature.
 */
export function copyMetric<T extends BaseMetricCore>(metric: T): T {
  return Object.assign(Object.create(Object.getPrototypeOf(metric)), metric);
}

/**
 * Whether a copy would be independent. Private `#fields` aren't copied, and a
 * method written as an arrow function still writes to the metric it came from.
 */
export function canCopyMetric(metric: BaseMetricCore): boolean {
  if (Object.values(metric).some((value) => typeof value === "function"))
    return false;
  let prototype = Object.getPrototypeOf(metric);
  while (prototype && prototype !== BaseMetricCore.prototype) {
    const source = Function.prototype.toString.call(prototype.constructor);
    if (/\bthis\.#|__classPrivateField/.test(source)) return false;
    prototype = Object.getPrototypeOf(prototype);
  }
  return true;
}
