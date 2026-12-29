// Port of `deepeval/test_run/github_actions.py`: link a `deepeval test run`
// from GitHub Actions to its repository, so it's listed on the CI/CD page.

import * as fs from "fs";
import { getSettings } from "@/config/settings";
import { Api, Endpoints, HttpMethods } from "@/confident/api";

const PULL_REQUEST_EVENTS = ["pull_request", "pull_request_target"];
const BRANCH_EVENTS = ["push", "workflow_dispatch", "schedule"];

type Env = Record<string, string | undefined>;

export interface GitContext {
  repoOwner: string;
  repoName: string;
  repoId: number;
  refType: "PULL_REQUEST" | "BRANCH";
  headSha: string;
  baseBranch: string;
  defaultBranch: string;
  prNumber?: number;
  headBranch?: string;
  workflowRunId?: number;
  workflowRunAttempt?: number;
}

/** The parts of GitHub's event payload that are read here. */
interface EventPayload {
  repository?: { id?: number; default_branch?: string };
  pull_request?: {
    number?: number;
    head?: { sha?: string; ref?: string };
    base?: { ref?: string };
  };
}

function readEventPayload(env: Env): EventPayload {
  if (!env.GITHUB_EVENT_PATH) return {};
  try {
    const payload = JSON.parse(fs.readFileSync(env.GITHUB_EVENT_PATH, "utf-8"));
    return payload && typeof payload === "object" ? payload : {};
  } catch {
    return {};
  }
}

function positiveInt(value: unknown): number | undefined {
  const number = Number(value);
  return Number.isInteger(number) && number > 0 ? number : undefined;
}

/**
 * The repository, commit and pull request of the current GitHub Actions run, or
 * `undefined` outside of it, and for an event that has no branch or pull
 * request, such as a tag push.
 */
export function getGitContext(env: Env = process.env): GitContext | undefined {
  if (env.GITHUB_ACTIONS !== "true") return undefined;

  const [repoOwner, repoName] = (env.GITHUB_REPOSITORY ?? "").split("/");
  const event = env.GITHUB_EVENT_NAME ?? "";
  const { repository, pull_request: pullRequest } = readEventPayload(env);
  const repoId = positiveInt(env.GITHUB_REPOSITORY_ID || repository?.id);

  let refType: GitContext["refType"];
  let headSha: string | undefined;
  let baseBranch: string | undefined;
  let headBranch: string | undefined;
  let prNumber: number | undefined;
  if (PULL_REQUEST_EVENTS.includes(event)) {
    refType = "PULL_REQUEST";
    prNumber = positiveInt(pullRequest?.number);
    if (prNumber === undefined) return undefined;
    // `GITHUB_SHA` is a temporary merge commit on these events.
    headSha = pullRequest?.head?.sha;
    headBranch = pullRequest?.head?.ref || env.GITHUB_HEAD_REF;
    baseBranch = pullRequest?.base?.ref || env.GITHUB_BASE_REF;
  } else if (
    BRANCH_EVENTS.includes(event) &&
    (env.GITHUB_REF_TYPE ?? "branch") === "branch"
  ) {
    refType = "BRANCH";
    headSha = env.GITHUB_SHA;
    baseBranch = env.GITHUB_REF_NAME;
  } else {
    return undefined;
  }

  // Scheduled runs are always on the default branch, and their payload doesn't
  // have the repository.
  const defaultBranch =
    repository?.default_branch ||
    (event === "schedule" ? baseBranch : undefined);
  if (
    !repoOwner ||
    !repoName ||
    !repoId ||
    !headSha ||
    !baseBranch ||
    !defaultBranch
  )
    return undefined;

  return {
    repoOwner,
    repoName,
    repoId,
    refType,
    headSha,
    baseBranch,
    defaultBranch,
    prNumber,
    headBranch: headBranch || undefined,
    workflowRunId: positiveInt(env.GITHUB_RUN_ID),
    workflowRunAttempt: positiveInt(env.GITHUB_RUN_ATTEMPT),
  };
}

/**
 * Never throws: a failure here must not change the run's exit code, and an older
 * Confident AI server answers this call with an error.
 */
export async function linkTestRunToRepository(
  testRunId: string,
  exitCode: number,
): Promise<void> {
  try {
    if (getSettings().CONFIDENT_CI_LINK_OPT_OUT) return;
    const git = getGitContext();
    if (!git) return;
    const repository = `${git.repoOwner}/${git.repoName}`;
    try {
      await new Api().sendRequest(
        HttpMethods.POST,
        Endpoints.EVAL_GATE_UNIT_TEST_RUNS_ENDPOINT,
        { testRunId, exitCode, git },
      );
      console.log(
        `✓ Linked this test run to ${repository} on Confident AI's CI/CD page.`,
      );
    } catch (error) {
      console.warn(
        `⚠ Couldn't link this test run to ${repository} on Confident AI's CI/CD page: ${(error as Error).message}`,
      );
    }
  } catch (error) {
    console.warn(
      `⚠ Couldn't link this test run to its repository: ${(error as Error).message}`,
    );
  }
}
