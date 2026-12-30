import * as fs from "fs";
import { createInterface } from "readline";
import { envBool } from "@/env-flags";
import { DeepEvalError } from "@/errors";
import {
  IncompleteUploadError,
  postPersistedTestRun,
  type PersistedCase,
  type PostedTestRun,
  type PostTestRunOptions,
} from "@/evaluate/confident";
import type { DisplayConfig } from "@/evaluate/configs";
import {
  exportTestRun,
  saveLatestTestRun,
  summarizeCases,
  type LocalTestRun,
} from "@/evaluate/test-run/local";
import {
  InspectLoadError,
  InspectUnavailableError,
  runInspect,
} from "@/inspect";
import { getLogger } from "@/logger";
import { formatSource } from "@/sqlite-store/store";

const logger = getLogger("deepeval.test-run");

export interface FinishedTestRun extends PostedTestRun {
  /** What `deepeval inspect` opens this run from, if it was saved. */
  source: string | null;
}

function saveLatest(run: LocalTestRun): string | null {
  try {
    return saveLatestTestRun(run);
  } catch (error) {
    logger.warning(`Could not save the test run locally: ${error}`);
    return null;
  }
}

const POSTED_KEY = "__deepeval_posted_test_run__";
const shared = globalThis as { [POSTED_KEY]?: string[] };

/**
 * The runs `deepeval test run` posted. Kept on `globalThis` as Vitest wraps the
 * run up from its own copy of this module.
 */
export const postedTestRun = {
  get: () => shared[POSTED_KEY] ?? [],
  set: ({ testRunId, otherTestRunId }: Partial<PostedTestRun>) => {
    shared[POSTED_KEY] = [testRunId, otherTestRunId].filter((id) => id != null);
  },
};

/** Save and post a run. How every way of running evals ends. */
export async function finishTestRun(
  cases: PersistedCase[],
  runDuration: number,
  options: PostTestRunOptions &
    Pick<DisplayConfig, "resultsFolder" | "resultsSubfolder"> = {},
): Promise<FinishedTestRun> {
  if (cases.length === 0) return { link: null, testRunId: null, source: null };
  const { resultsFolder, resultsSubfolder, ...postOptions } = options;
  const run: LocalTestRun = {
    link: null,
    savedAt: new Date().toISOString(),
    runDuration,
    official: options.official ?? false,
    identifier: options.identifier,
    hyperparameters: options.hyperparameters,
    ...summarizeCases(cases),
    cases,
  };
  // Saved before posting so `deepeval view` can upload it later if the post
  // fails or there is no API key yet.
  const isSaved = saveLatest(run) !== null;

  let posted: PostedTestRun = {
    link: null,
    testRunId: null,
  };
  let failure: unknown;
  try {
    posted = await postPersistedTestRun(cases, runDuration, postOptions);
  } catch (error) {
    // Thrown once the results are saved where they were asked for.
    failure = error;
  }
  run.link = posted.link;
  run.testRunId = posted.testRunId;
  let source = saveLatest(run);

  const exported = exportTestRun(run, { resultsFolder, resultsSubfolder });
  if (exported) {
    const isDatabase = exported.runId !== undefined;
    source = isDatabase
      ? formatSource(exported.path, exported.runId as number)
      : exported.path;
    console.log(
      `✅ Test run saved to: ${exported.path}` +
        (isDatabase ? ` (run id ${exported.runId})` : ""),
    );
  }
  if (failure !== undefined)
    throw new DeepEvalError(
      `Couldn't upload the test run to Confident AI: ${(failure as Error).message}` +
        (!isSaved
          ? ""
          : failure instanceof IncompleteUploadError
            ? "\nIts results are saved. `npx deepeval view` uploads all of them again, as a new test run."
            : "\nIts results are saved. Upload them with: npx deepeval view"),
    );
  return { ...posted, source };
}

/** The answer, or `null` if the prompt was closed, as Ctrl+C does. */
function ask(question: string): Promise<string | null> {
  const readline = createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  return new Promise((resolve) => {
    readline.once("close", () => resolve(null));
    readline.question(question, (answer) => {
      resolve(answer.trim().toLowerCase());
      readline.close();
    });
  });
}

/** Port of `deepeval/evaluate/inspect_prompt.py`. */
export async function offerInspect(
  source: string | null,
  cases: PersistedCase[],
): Promise<void> {
  if (!source || envBool("DEEPEVAL_NO_INSPECT_PROMPT")) return;
  if (!process.stdin.isTTY || !process.stdout.isTTY) return;
  // It shows traces, so there'd be nothing to see without one.
  if (!cases.some(({ entry }) => entry.trace != null)) return;
  if (!fs.existsSync(source.split("#")[0])) return;

  const answer = await ask("\n→ Open run in deepeval inspect? [Y/n]: ");
  if (answer === null) {
    console.log();
    return;
  }
  if (answer === "n" || answer === "no") {
    console.log(`→ You can inspect later with: npx deepeval inspect ${source}`);
    return;
  }
  try {
    await runInspect({ target: source });
  } catch (error) {
    if (
      !(error instanceof InspectLoadError) &&
      !(error instanceof InspectUnavailableError)
    )
      throw error;
    console.error(error.message);
  }
}
