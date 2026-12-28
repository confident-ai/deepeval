import * as fs from "fs";
import * as path from "path";
import { isReadOnlyFileSystem } from "@/config/utils";
import { HIDDEN_DIR } from "@/constants";

/** What a `deepeval test run` was asked to do. */
export interface TestRunInvocation {
  paths: string[];
  flags: string[];
}

/** Not Python's file: its tests can't be run by the Node workflow. */
const FILE = ".latest_test_run_args_ts.json";

const filePath = () => path.join(process.cwd(), HIDDEN_DIR, FILE);

/** Remember a run, so `deepeval link-ci` can run the same tests in CI. */
export function saveInvocation(invocation: TestRunInvocation): void {
  if (isReadOnlyFileSystem()) return;
  try {
    fs.mkdirSync(path.dirname(filePath()), { recursive: true });
    fs.writeFileSync(filePath(), JSON.stringify(invocation), "utf-8");
  } catch {
    // Only a convenience: `link-ci` can be given the path instead.
  }
}

export function loadInvocation(): TestRunInvocation | undefined {
  const isStrings = (value: unknown): value is string[] =>
    Array.isArray(value) && value.every((item) => typeof item === "string");
  try {
    const saved = JSON.parse(fs.readFileSync(filePath(), "utf-8"));
    if (isStrings(saved.paths) && saved.paths.length && isStrings(saved.flags))
      return saved;
  } catch {
    // Missing or corrupted.
  }
  return undefined;
}
