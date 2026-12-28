// Readers for the env vars `deepeval test run` sets for its workers. Kept
// dependency-free so metrics and the evaluate pipeline can both use it without
// import cycles.

import { parseBool } from "@/config/utils";
import {
  DEEPEVAL_DISPLAY,
  DEEPEVAL_MAX_CONCURRENT,
  DEEPEVAL_VERBOSE_MODE,
  ENABLE_DEEPEVAL_CACHE,
  IGNORE_DEEPEVAL_ERRORS,
  SKIP_DEEPEVAL_MISSING_PARAMS,
} from "@/constants";

export function envBool(name: string): boolean | undefined {
  return parseBool(process.env[name]);
}

export function envNumber(name: string): number | undefined {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === "") return undefined;
  const value = Number(raw);
  return Number.isFinite(value) ? value : undefined;
}

/** Which test cases to print at the end of a run (Python's `--display`). */
export type TestRunDisplay = "all" | "passing" | "failing";

export function getDisplay(): TestRunDisplay {
  const raw = (process.env[DEEPEVAL_DISPLAY] || "").trim().toLowerCase();
  return raw === "passing" || raw === "failing" ? raw : "all";
}

export function isVerboseMode(): boolean {
  return envBool(DEEPEVAL_VERBOSE_MODE) ?? false;
}

export function shouldIgnoreErrors(): boolean {
  return envBool(IGNORE_DEEPEVAL_ERRORS) ?? false;
}

export function shouldSkipOnMissingParams(): boolean {
  return envBool(SKIP_DEEPEVAL_MISSING_PARAMS) ?? false;
}

export function shouldUseCache(): boolean {
  return envBool(ENABLE_DEEPEVAL_CACHE) ?? false;
}

export function getMaxConcurrent(): number {
  const value = envNumber(DEEPEVAL_MAX_CONCURRENT);
  return value && value > 0 ? Math.floor(value) : 100;
}

/**
 * `Promise.all(items.map(fn))` bounded to `limit` in flight; order preserved.
 * Starts are at least `throttleMs` apart, and stop once one has failed. What's
 * already running then finishes first, so nothing goes on after the rejection.
 */
export async function mapWithConcurrency<T, R>(
  items: T[],
  limit: number,
  fn: (item: T, index: number) => Promise<R>,
  throttleMs = 0,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  let failure: { error: unknown } | undefined;
  let nextStart = 0;

  const work = async () => {
    while (!failure && next < items.length) {
      const index = next++;
      if (throttleMs > 0) {
        const start = Math.max(Date.now(), nextStart);
        nextStart = start + throttleMs;
        await new Promise((resolve) => setTimeout(resolve, start - Date.now()));
        if (failure) return;
      }
      try {
        results[index] = await fn(items[index], index);
      } catch (error) {
        failure ??= { error };
      }
    }
  };
  const workers = Math.min(Math.max(1, limit), items.length);
  await Promise.all(Array.from({ length: workers }, work));
  if (failure) throw (failure as { error: unknown }).error;
  return results;
}
