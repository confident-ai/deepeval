import * as path from "path";
import {
  BENCHEVAL_DISPLAY,
  BENCHEVAL_IDENTIFIER,
  BENCHEVAL_MAX_CONCURRENT,
  BENCHEVAL_OFFICIAL,
  BENCHEVAL_RESULTS_DIR,
  BENCHEVAL_RUNNING,
  BENCHEVAL_VERBOSE_MODE,
  ENABLE_BENCHEVAL_CACHE,
  IGNORE_BENCHEVAL_ERRORS,
  SKIP_BENCHEVAL_MISSING_PARAMS,
} from "@/constants";
import { type TestRunDisplay } from "@/env-flags";
import { createTestRunResultsDir } from "@/utils";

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
}

export async function runTest(opts: TestRunOptions): Promise<number> {
  const resultsDir = createTestRunResultsDir();

  const env: Record<string, string> = {
    [BENCHEVAL_RUNNING]: "1",
    [BENCHEVAL_RESULTS_DIR]: resultsDir,
  };
  if (opts.official) env[BENCHEVAL_OFFICIAL] = "1";
  if (opts.identifier) env[BENCHEVAL_IDENTIFIER] = opts.identifier;
  if (opts.ignoreErrors) env[IGNORE_BENCHEVAL_ERRORS] = "1";
  if (opts.skipOnMissingParams) env[SKIP_BENCHEVAL_MISSING_PARAMS] = "1";
  if (opts.verbose) env[BENCHEVAL_VERBOSE_MODE] = "1";
  if (opts.useCache) env[ENABLE_BENCHEVAL_CACHE] = "1";
  if (opts.display) env[BENCHEVAL_DISPLAY] = opts.display;
  if (opts.maxConcurrent != null) {
    env[BENCHEVAL_MAX_CONCURRENT] = String(opts.maxConcurrent);
  }
  Object.assign(process.env, env);

  const setupFile = path.join(__dirname, "../integrations/vitest/index.mjs");
  const globalSetupFile = path.join(
    __dirname,
    "../integrations/vitest/global-setup.mjs",
  );

  const { startVitest } = await import("vitest/node");
  const vitest = await startVitest("test", opts.paths, {
    watch: false,
    setupFiles: [setupFile],
    globalSetup: [globalSetupFile],
    env,
    testTimeout: 120_000,
    hookTimeout: 120_000,
  });

  if (!vitest) return 1;
  const failed = vitest.state.getCountOfFailedTests() > 0;
  await vitest.close();
  return failed ? 1 : 0;
}
