// Local test-run artifacts, mirroring Python's test run cache. The temp JSONL
// directory each worker appends to is deleted after wrap-up, so without these
// files nothing survives a run.

import * as fs from "fs";
import * as path from "path";
import {
  HIDDEN_DIR,
  LATEST_TEST_RUN_FILE,
  DEEPEVAL_RESULTS_FOLDER,
} from "@/constants";
import { isReadOnlyFileSystem } from "@/config/utils";
// `store.ts` only touches `node:sqlite` when a database is actually opened,
// so importing it here costs the JSON path nothing.
import { LOCAL_STORE_SQLITE, resolveLocalStoreMode } from "@/sqlite-store/mode";
import { resolveDbPath, writeTestRun } from "@/sqlite-store/store";
import type { PersistedCase } from "@/evaluate/confident";
import type { ProcessedHyperparameters } from "@/evaluate/hyperparameters";

export interface LocalTestRun {
  /** Confident AI link, once the run has been posted. */
  link: string | null;
  testRunId?: string | null;
  savedAt: string;
  runDuration: number;
  official: boolean;
  identifier?: string;
  hyperparameters?: ProcessedHyperparameters;
  testPassed: number;
  testFailed: number;
  cases: PersistedCase[];
}

function latestTestRunPath(): string {
  return path.join(process.cwd(), HIDDEN_DIR, LATEST_TEST_RUN_FILE);
}

export function saveLatestTestRun(run: LocalTestRun): string {
  const file = latestTestRunPath();
  if (isReadOnlyFileSystem()) return file;
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(run, null, 2), "utf-8");
  return file;
}

export function readLatestTestRun(): LocalTestRun | null {
  try {
    const raw = fs.readFileSync(latestTestRunPath(), "utf-8");
    const parsed = JSON.parse(raw) as LocalTestRun;
    return Array.isArray(parsed.cases) ? parsed : null;
  } catch {
    return null;
  }
}

export function deleteLatestTestRun(): void {
  if (isReadOnlyFileSystem()) return;
  try {
    fs.rmSync(latestTestRunPath(), { force: true });
  } catch {}
}

function timestamp(): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  const d = new Date();
  return (
    `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}` +
    `_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`
  );
}

export interface ExportOptions {
  /** Takes precedence over `DEEPEVAL_RESULTS_FOLDER`. */
  resultsFolder?: string;
  resultsSubfolder?: string;
}

function resolveResultsFolder(options: ExportOptions): string | undefined {
  const folder = (
    options.resultsFolder || process.env[DEEPEVAL_RESULTS_FOLDER]
  )?.trim();
  if (!folder) return undefined;
  return path.join(folder, options.resultsSubfolder ?? "");
}

/**
 * Returns the path written, or null when no results folder is set or the file
 * system is read-only.
 */
export function exportTestRunJson(
  run: LocalTestRun,
  options: ExportOptions = {},
): string | null {
  const folder = resolveResultsFolder(options);
  if (!folder || isReadOnlyFileSystem()) return null;
  fs.mkdirSync(folder, { recursive: true });
  const name = `test_run_${timestamp()}`;
  const content = JSON.stringify(run, null, 2);
  // Runs in the same second get `_2`, `_3`, … rather than replacing each other.
  for (let attempt = 1; ; attempt++) {
    const suffix = attempt === 1 ? "" : `_${attempt}`;
    const file = path.join(folder, `${name}${suffix}.json`);
    try {
      fs.writeFileSync(file, content, { encoding: "utf-8", flag: "wx" });
      return file;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }
  }
}

export interface ExportedTestRun {
  /** `"json"` or `"sqlite"`. */
  mode: "json" | "sqlite";
  /** File written (json) or database path (sqlite). */
  path: string;
  /** Row id in `deepeval.db`; only set for sqlite. */
  runId?: number;
}

/**
 * Persist a finished run according to `DEEPEVAL_LOCAL_STORE`.
 *
 * - `json` (default): `exportTestRunJson`, i.e. a `test_run_<ts>.json` in
 *   `DEEPEVAL_RESULTS_FOLDER` when that is set; `null` otherwise.
 * - `sqlite`: appends the run to `deepeval.db` (in `DEEPEVAL_RESULTS_FOLDER`
 *   or the cache dir). Storage failures are reported as a warning and yield
 *   `null` so a locked or read-only database never fails the evaluation.
 *
 * Asking for sqlite on a Node older than 24 throws `SqliteUnsupportedError`
 * from `resolveLocalStoreMode` — that is a configuration error, not a
 * storage hiccup, so it is not swallowed here.
 */
export function exportTestRun(
  run: LocalTestRun,
  options: ExportOptions = {},
): ExportedTestRun | null {
  if (resolveLocalStoreMode() !== LOCAL_STORE_SQLITE) {
    try {
      const file = exportTestRunJson(run, options);
      return file ? { mode: "json", path: file } : null;
    } catch (error) {
      console.warn(
        `Warning: failed to save test run to ${resolveResultsFolder(options)}: ${(error as Error).message}`,
      );
      return null;
    }
  }

  if (isReadOnlyFileSystem()) return null;
  const dbPath = resolveDbPath(resolveResultsFolder(options));
  try {
    const runId = writeTestRun(run, dbPath);
    return { mode: "sqlite", path: dbPath, runId };
  } catch (e) {
    console.warn(
      `Warning: failed to save test run to ${dbPath}: ${(e as Error).message}`,
    );
    return null;
  }
}

export function summarizeCases(cases: PersistedCase[]): {
  testPassed: number;
  testFailed: number;
} {
  let testPassed = 0;
  let testFailed = 0;
  for (const { entry, displayOnly } of cases) {
    // Part of another case, which it already fails.
    if (displayOnly) continue;
    if (entry.success) testPassed += 1;
    else if (entry.success === false) testFailed += 1;
  }
  return { testPassed, testFailed };
}
