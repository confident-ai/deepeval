"""Names `deepeval link-ci` writes into a repository or shows its user.

Rename them here. The eval gate's check name and action also appear in
confident-cloud's setup workflow and in confident-actions, so change those
together. Repositories already set up keep the files they committed.
"""

from pathlib import Path

DEFAULT_BRANCH_NAME = "deepeval/link-ci-cd"
CONFIDENT_API_KEY_SECRET = "CONFIDENT_API_KEY"
DEFAULT_JUDGE_SECRET = "OPENAI_API_KEY"

WORKFLOW_PATH = ".github/workflows/deepeval.yml"
WORKFLOW_NAME = "DeepEval"
WORKFLOW_JOB_ID = "deepeval"
WORKFLOW_JOB_NAME = "deepeval test run"
WORKFLOW_TEST_STEP_NAME = "Run deepeval tests"
TEST_RUN_COMMAND = "deepeval test run"
COMMIT_MESSAGE = "Run deepeval tests on every pull request"

EVAL_GATE_CHECK_NAME = "Confident PR Eval Gate"
EVAL_GATE_ACTION = "confident-ai/confident-actions/actions/eval-gate@v1"
EVAL_GATE_ACTION_NAME = EVAL_GATE_ACTION.split("@", 1)[0]
EVAL_GATE_WORKFLOW_PATH = ".github/workflows/confident-eval-gate.yml"
EVAL_GATE_JOB_ID = "eval-gate"
EVAL_GATE_COMMIT_MESSAGE = "Gate pull requests on Confident AI evals"
EVAL_GATE_ENTRYPOINT_PATH = "confident_eval.py"
EVAL_GATE_ENTRYPOINT_MODULE = Path(EVAL_GATE_ENTRYPOINT_PATH).stem
EVAL_GATE_RUN_SIGNATURE = "run(input)"
MULTI_TURN_EVAL_GATE_RUN_SIGNATURE = "run(input, turns, thread_id)"

EVAL_GATE_ENTRYPOINT = f"""# Keep this file at the repository root and keep the function named `run` —
# Confident's runner imports it as `from {EVAL_GATE_ENTRYPOINT_MODULE} import run`.
def run(input):
    \"\"\"Return your LLM app's output for a single input, as a string.

    Confident calls this once for every item it gates each PR on — the goldens
    in your pinned dataset and/or the adversarial attacks in your frozen attack suite —
    scores the outputs, and gates the PR on regressions vs. your base branch.

    - `input` is one dataset input or one attack prompt (always a string for attacks);
      run() must take exactly this one argument.
    - Return your app's output as a string. Returning None (or not returning)
      is scored against the text "None", not a real answer.
    \"\"\"
    # TODO: call your application and return its output as a string
    raise NotImplementedError("Implement run() to call your app")
"""

MULTI_TURN_EVAL_GATE_ENTRYPOINT = f"""# Keep this file at the repository root and keep the function named `run` —
# Confident's runner imports it as `from {EVAL_GATE_ENTRYPOINT_MODULE} import run`.
def run(input, turns=None, thread_id=None):
    \"\"\"Return your LLM app's reply to a simulated user's message.

    Confident simulates a conversation for every golden in your multi-turn dataset on
    each PR. It writes the user's messages and calls this once per message, then
    scores the conversations and gates the PR on regressions vs. your base branch.

    - `input` is the user's latest message.
    - `turns` is the conversation so far, including that message. Each turn has a
      `role` ("user" or "assistant") and `content`.
    - `thread_id` identifies the conversation, for apps that keep their own history.
    - Return the reply as a string, or as a deepeval Turn to also send the tools it
      called and the context it retrieved.

    Adversarial attacks, if you gate on them too, are single messages: they come with
    only `input`, so keep the other arguments optional.
    \"\"\"
    # TODO: call your application and return its reply
    raise NotImplementedError("Implement run() to call your app")
"""
