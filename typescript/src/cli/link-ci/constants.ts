// Names `deepeval link-ci` writes into a repository, the same as Python's.

export const DEFAULT_BRANCH_NAME = "deepeval/link-ci-cd";
export const CONFIDENT_API_KEY_SECRET = "CONFIDENT_API_KEY";
export const DEFAULT_JUDGE_SECRET = "OPENAI_API_KEY";
export const WORKFLOW_PATH = ".github/workflows/deepeval.yml";
export const TEST_RUN_COMMAND = "deepeval test run";
export const COMMIT_MESSAGE = "Run deepeval tests on every pull request";

export const EVAL_GATE_NAME = "Confident PR Eval Gate";
export const EVAL_GATE_ACTION =
  "confident-ai/confident-actions/actions/eval-gate";
export const EVAL_GATE_WORKFLOW_PATH =
  ".github/workflows/confident-eval-gate.yml";
export const EVAL_GATE_COMMIT_MESSAGE =
  "Gate pull requests on Confident AI evals";
export const EVAL_GATE_ENTRYPOINT_PATH = "confident_eval.ts";
/** The other files the check runs, any of which can be there already. */
export const EVAL_GATE_ENTRYPOINTS = [
  EVAL_GATE_ENTRYPOINT_PATH,
  "confident_eval.mts",
  "confident_eval.cts",
  "confident_eval.js",
  "confident_eval.mjs",
  "confident_eval.cjs",
];
/** The check uses this one over any of the others. */
export const EVAL_GATE_PYTHON_ENTRYPOINT = "confident_eval.py";
export const EVAL_GATE_RUN_SIGNATURE = "run(input)";
export const MULTI_TURN_EVAL_GATE_RUN_SIGNATURE =
  "run(input, { turns, threadId })";
export const MULTI_TURN_EVAL_GATE_PYTHON_RUN_SIGNATURE =
  "run(input, turns, thread_id)";

export const EVAL_GATE_ENTRYPOINT = `/**
 * Return your LLM app's output for a single input, as a string.
 *
 * Keep this file at the repository root and keep the export named \`run\`.
 * Confident calls it once for every item it gates each PR on (the goldens in
 * your pinned dataset and/or the adversarial attacks in your frozen attack
 * suite), scores the outputs, and gates the PR on regressions vs. your base
 * branch.
 *
 * \`input\` is one dataset input or one attack prompt.
 */
export async function run(input: string): Promise<string> {
  // TODO: call your application and return its output as a string
  throw new Error("Implement run() to call your app");
}
`;

export const MULTI_TURN_EVAL_GATE_ENTRYPOINT = `interface Conversation {
  turns: { role: "user" | "assistant"; content: string }[];
  threadId: string;
}

/**
 * Return your LLM app's reply to a simulated user's message.
 *
 * Keep this file at the repository root and keep the export named \`run\`.
 * Confident simulates a conversation for every golden in your multi-turn dataset
 * on each PR. It writes the user's messages and calls this once per message, then
 * scores the conversations and gates the PR on regressions vs. your base branch.
 *
 * - \`input\` is the user's latest message.
 * - \`turns\` is the conversation so far, including that message.
 * - \`threadId\` identifies the conversation, for apps that keep their own history.
 * - Return the reply as a string, or as a deepeval \`Turn\` to also send the tools
 *   it called and the context it retrieved.
 *
 * Adversarial attacks, if you gate on them too, are conversations of one message.
 */
export async function run(input: string, { turns, threadId }: Conversation) {
  // TODO: call your application and return its reply
  throw new Error("Implement run() to call your app");
}
`;
