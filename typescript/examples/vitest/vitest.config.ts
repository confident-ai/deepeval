import { defineConfig } from "vitest/config";

// Example Vitest config for using bencheval in your own project: register the
// matchers + per-test trace capture via `setupFiles`, and post one TestRun at
// the end via `globalSetup`. `testTimeout` is raised because LLM-based metrics
// make network calls (Vitest's 5s default is too short).
//
// In practice you normally don't need this file at all — `bencheval test run`
// injects the same setup/globalSetup for you. It's shown here for reference and
// for running the examples with plain `vitest`.
export default defineConfig({
  test: {
    setupFiles: ["bencheval/vitest"],
    globalSetup: ["bencheval/vitest/global-setup"],
    testTimeout: 120_000,
    hookTimeout: 120_000,
  },
});
