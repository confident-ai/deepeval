import * as path from "path";
import {
  DEEPEVAL_DISPLAY,
  DEEPEVAL_IDENTIFIER,
  DEEPEVAL_MAX_CONCURRENT,
  DEEPEVAL_OFFICIAL,
  DEEPEVAL_REPEAT,
  DEEPEVAL_RESULTS_DIR,
  DEEPEVAL_RUNNING,
  DEEPEVAL_VERBOSE_MODE,
  ENABLE_DEEPEVAL_CACHE,
  IGNORE_DEEPEVAL_ERRORS,
  SKIP_DEEPEVAL_MISSING_PARAMS,
} from "@/constants";
import { type TestRunDisplay } from "@/env-flags";
import { createTestRunResultsDir } from "@/utils";
import { printLinkCiHint } from "@/cli/link-ci/command";
import { saveInvocation } from "@/cli/link-ci/invocation";
import { postedTestRun } from "@/evaluate/test-run/finish";
import { linkTestRunToRepository } from "@/evaluate/test-run/github-actions";
import { isInCi } from "@/telemetry/runtime";

export interface TestRunOptions {
  paths: string[];
  official?: boolean;
  identifier?: string;
  ignoreErrors?: boolean;
  skipOnMissingParams?: boolean;
  verbose?: boolean;
  display?: TestRunDisplay;
  maxConcurrent?: number;
  useCache?: boolean;
  numProcesses?: number;
  repeat?: number;
  exitOnFirstFailure?: boolean;
}

/** The options that mean the same in CI as they do here. */
function repeatableFlags(opts: TestRunOptions): string[] {
  return [
    ...(opts.exitOnFirstFailure ? ["-x"] : []),
    ...(opts.identifier ? ["--identifier", opts.identifier] : []),
    ...(opts.numProcesses != null ? ["-n", String(opts.numProcesses)] : []),
    ...(opts.repeat != null ? ["-r", String(opts.repeat)] : []),
    ...(opts.ignoreErrors ? ["-i"] : []),
    ...(opts.skipOnMissingParams ? ["-s"] : []),
    ...(opts.maxConcurrent != null
      ? ["--max-concurrent", String(opts.maxConcurrent)]
      : []),
  ];
}

export async function runTest(opts: TestRunOptions): Promise<number> {
  const resultsDir = createTestRunResultsDir();

  const env: Record<string, string> = {
    [DEEPEVAL_RUNNING]: "1",
    [DEEPEVAL_RESULTS_DIR]: resultsDir,
  };
  if (opts.official) env[DEEPEVAL_OFFICIAL] = "1";
  if (opts.identifier) env[DEEPEVAL_IDENTIFIER] = opts.identifier;
  if (opts.ignoreErrors) env[IGNORE_DEEPEVAL_ERRORS] = "1";
  if (opts.skipOnMissingParams) env[SKIP_DEEPEVAL_MISSING_PARAMS] = "1";
  if (opts.verbose) env[DEEPEVAL_VERBOSE_MODE] = "1";
  // Cached results would make every repeat the same.
  if (opts.useCache && opts.repeat == null) env[ENABLE_DEEPEVAL_CACHE] = "1";
  if (opts.repeat != null) env[DEEPEVAL_REPEAT] = String(opts.repeat);
  if (opts.display) env[DEEPEVAL_DISPLAY] = opts.display;
  if (opts.maxConcurrent != null) {
    env[DEEPEVAL_MAX_CONCURRENT] = String(opts.maxConcurrent);
  }
  Object.assign(process.env, env);

  const setupFile = path.join(__dirname, "../integrations/vitest/index.mjs");
  const globalSetupFile = path.join(
    __dirname,
    "../integrations/vitest/global-setup.mjs",
  );

  postedTestRun.set(null);
  const { startVitest } = await import("vitest/node");
  const vitest = await startVitest("test", opts.paths, {
    watch: false,
    setupFiles: [setupFile],
    globalSetup: [globalSetupFile],
    env,
    testTimeout: 120_000,
    hookTimeout: 120_000,
    ...(opts.exitOnFirstFailure && { bail: 1 }),
    // Before Vitest 4, a `maxWorkers` below the default `minWorkers` fails.
    ...(opts.numProcesses != null && {
      maxWorkers: opts.numProcesses,
      minWorkers: 1,
    }),
  });

  if (!vitest) return 1;
  const failed = vitest.state.getCountOfFailedTests() > 0;
  await vitest.close();
  // Vitest's own code covers what isn't a failed test, such as a test file that
  // couldn't be imported.
  const exitCode = failed ? 1 : Number(process.exitCode ?? 0);

  const testRunId = postedTestRun.get();
  if (testRunId) await linkTestRunToRepository(testRunId, exitCode);
  if (!isInCi()) {
    saveInvocation({ paths: opts.paths, flags: repeatableFlags(opts) });
    printLinkCiHint();
  }
  return exitCode;
}
