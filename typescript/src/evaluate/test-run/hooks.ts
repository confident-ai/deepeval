type TestRunEndHook = () => unknown;

const HOOKS_KEY = "__deepeval_test_run_end_hooks__";

// On `globalThis`, since the setup file and a test file can each load their own
// copy of this module.
function registry(): Set<TestRunEndHook> {
  const scope = globalThis as { [HOOKS_KEY]?: Set<TestRunEndHook> };
  return (scope[HOOKS_KEY] ??= new Set());
}

/**
 * Run `fn` when `deepeval test run` has finished the test file that calls this.
 * Vitest runs each file in its own worker, which is where `fn` lives, so with
 * several files it doesn't wait for the others.
 */
export function onTestRunEnd(fn: TestRunEndHook): void {
  registry().add(fn);
}

/** @internal */
export async function runTestRunEndHooks(): Promise<void> {
  const hooks = [...registry()];
  registry().clear();
  for (const hook of hooks) await hook();
}
