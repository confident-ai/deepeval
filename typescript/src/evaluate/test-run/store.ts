import * as fs from "fs";
import * as path from "path";
import { DEEPEVAL_RESULTS_DIR } from "@/constants";
import { getDisplay, type TestRunDisplay } from "@/env-flags";
import { buildTestCaseEntry, type PersistedCase } from "@/evaluate/confident";
import {
  printHyperparametersWarning,
  printResultsTable,
} from "@/evaluate/console-report";
import { readHyperparameters } from "@/evaluate/hyperparameters";
import { finishTestRun, postedTestRun } from "@/evaluate/test-run/finish";
import { EvaluatedCase, MetricData, TestResult } from "@/evaluate/types";

export function getResultsDir(): string | null {
  return process.env[DEEPEVAL_RESULTS_DIR] || null;
}

let workerCaseCount = 0;
function workerFilePath(dir: string): string {
  return path.join(dir, `worker-${process.pid}.jsonl`);
}

export function persistCase(evaluatedCase: EvaluatedCase): void {
  const dir = getResultsDir();
  if (!dir) return;
  const persisted = buildTestCaseEntry(evaluatedCase, workerCaseCount++);
  fs.appendFileSync(workerFilePath(dir), JSON.stringify(persisted) + "\n");
}

export function readPersistedCases(dir: string): PersistedCase[] {
  if (!fs.existsSync(dir)) return [];
  const cases: PersistedCase[] = [];
  for (const file of fs.readdirSync(dir)) {
    if (!file.endsWith(".jsonl")) continue;
    const content = fs.readFileSync(path.join(dir, file), "utf-8");
    for (const line of content.split("\n")) {
      if (line.trim()) cases.push(JSON.parse(line) as PersistedCase);
    }
  }
  return cases;
}

function persistedToTestResult(
  { conversational, entry, metricsData, classifications }: PersistedCase,
  index: number,
): TestResult {
  return {
    name: (entry.name as string) ?? `test_case_${index}`,
    success: entry.success as boolean | undefined,
    metricsData,
    classifications,
    conversational,
    index,
    input: entry.input as string | undefined,
    actualOutput: entry.actualOutput as string | undefined,
    expectedOutput: entry.expectedOutput as string | undefined,
    context: entry.context as string[] | undefined,
    retrievalContext: entry.retrievalContext as string[] | undefined,
    turns: entry.turns as TestResult["turns"],
  };
}

export interface WrapUpOptions {
  runDuration?: number;
  official?: boolean;
  identifier?: string;
  testFile?: string;
  printResults?: boolean;
  display?: TestRunDisplay;
}

export async function wrapUpTestRun(
  dir: string,
  options: WrapUpOptions = {},
): Promise<{ link: string | null; testRunId: string | null }> {
  const cases = readPersistedCases(dir);
  if (cases.length === 0) return { link: null, testRunId: null };

  // Written by `logHyperparameters()` in whichever worker ran the test file.
  const hyperparameters = readHyperparameters(dir);

  if (options.printResults ?? true) {
    // Every case still gets posted; `--display` only filters the terminal.
    printResultsTable(cases.map(persistedToTestResult), {
      display: options.display ?? getDisplay(),
    });
    printHyperparametersWarning(hyperparameters);
  }

  const finished = await finishTestRun(cases, options.runDuration ?? 0, {
    official: options.official ?? false,
    identifier: options.identifier,
    testFile: options.testFile,
    hyperparameters,
  });
  postedTestRun.set(finished.testRunId);
  return finished;
}

export function _resetWorkerCaseCount(): void {
  workerCaseCount = 0;
}

export type { MetricData };
