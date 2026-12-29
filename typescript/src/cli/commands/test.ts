import * as fs from "fs";
import { Command, InvalidArgumentError } from "commander";
import { type TestRunDisplay } from "@/env-flags";
import { runTest } from "@/cli/test-run";

const DISPLAY_CHOICES: TestRunDisplay[] = ["all", "passing", "failing"];

function parseDisplay(value: string): TestRunDisplay {
  const normalized = value.trim().toLowerCase();
  if (!DISPLAY_CHOICES.includes(normalized as TestRunDisplay)) {
    throw new InvalidArgumentError(
      `Expected one of ${DISPLAY_CHOICES.join(", ")}.`,
    );
  }
  return normalized as TestRunDisplay;
}

function parsePositiveInt(value: string): number {
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new InvalidArgumentError("Expected a positive integer.");
  }
  return parsed;
}

/**
 * Rewrite what Commander can't parse in `deepeval test run`: it has no
 * two-letter short options, so it reads `-id` as `-i -d`.
 *
 * `-i` used to take the identifier. Left alone, `-i "nightly"` would now ignore
 * errors and treat the name as a test file, so say what changed instead.
 */
export function normalizeTestRunArgs(argv: string[]): string[] {
  if (argv[2] !== "test" || argv[3] !== "run") return argv;
  return argv.map((arg, index) => {
    if (arg === "-id") return "--identifier";
    if (arg.startsWith("-id=")) return `--identifier=${arg.slice(4)}`;
    const value = argv[index + 1];
    if (
      arg === "-i" &&
      value !== undefined &&
      !value.startsWith("-") &&
      !fs.existsSync(value)
    ) {
      throw new Error(
        `-i is now short for --ignore-errors, and takes no value. To name this test run, use: -id "${value}". ` +
          `If "${value}" is a filter for your test files, put it before -i.`,
      );
    }
    return arg;
  });
}

export function registerTestCommands(program: Command): void {
  const test = program.command("test").description("Run deepeval test suites.");

  test
    .command("run")
    .description(
      "Run Vitest test files as a deepeval test run: evaluate toPass matcher " +
        "results and post them to Confident AI.",
    )
    .argument("<path...>", "Test file(s) or directory(ies) to run.")
    .option(
      "-o, --official",
      "Mark this run as the official baseline on Confident AI.",
    )
    .option(
      "--identifier <identifier>",
      "Identify this test run. Short form: -id.",
    )
    .option(
      "-i, --ignore-errors",
      "Go on when a metric throws an error, and count it as failed.",
    )
    .option(
      "-s, --skip-on-missing-params",
      "Skip test cases that are missing metric parameters.",
    )
    .option("-v, --verbose", "Turn on verbose logs for every metric.")
    .option(
      "-d, --display <display>",
      `Which test cases to display at the end (${DISPLAY_CHOICES.join("|")}).`,
      parseDisplay,
    )
    .option(
      "--max-concurrent <n>",
      "Maximum number of metrics evaluated at once.",
      parsePositiveInt,
    )
    .option(
      "-n, --num-processes <n>",
      "How many workers to run test files in at once.",
      parsePositiveInt,
    )
    .option(
      "-r, --repeat <n>",
      "Run each test case this many times, without the cache.",
      parsePositiveInt,
    )
    .option("-x, --exit-on-first-failure", "Stop after the first failed test.")
    .option("-c, --use-cache", "Reuse cached metric results where possible.")
    .action(async (paths: string[], options) => {
      const code = await runTest({
        paths,
        official: options.official,
        identifier: options.identifier,
        ignoreErrors: options.ignoreErrors,
        skipOnMissingParams: options.skipOnMissingParams,
        verbose: options.verbose,
        display: options.display,
        maxConcurrent: options.maxConcurrent,
        useCache: options.useCache,
        numProcesses: options.numProcesses,
        repeat: options.repeat,
        exitOnFirstFailure: options.exitOnFirstFailure,
      });
      process.exit(code);
    });
}
