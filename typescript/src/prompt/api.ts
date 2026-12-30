// What the prompt methods that use Confident AI's `/v2` API send and return.

import type { UserReference } from "@/confident/v2";

export interface PromptSummary {
  id: string;
  alias: string;
  type: "TEXT" | "LIST";
}

export interface PromptDetail extends PromptSummary {
  labels: string[];
}

export interface PromptLabel {
  label: string;
  version: string;
}

/** A tool as a commit has it. Pulling a prompt gives less of its schema. */
export interface PromptCommitTool {
  id: string;
  version: string;
  name: string;
  description: string | null;
  mode: string;
  schema: Record<string, unknown>;
}

export interface PromptCommit {
  id: string;
  hash: string;
  message: string;
}

export const PromptTestRunSource = {
  /** Started by a prompt action. */
  AUTOMATED: "automated",
  /** Started from an experiment on the platform. */
  EXPERIMENT: "experiment",
  /** Started through the API or an SDK. */
  API: "api",
} as const;
export type PromptTestRunSource =
  (typeof PromptTestRunSource)[keyof typeof PromptTestRunSource];

export interface PromptCommitTestRun {
  id: string;
  createdAt: string;
  identifier: string | null;
  status: string;
  source: PromptTestRunSource | null;
  testsPassed: number;
  testsFailed: number;
  totalTests: number;
  runDuration: number | null;
  evaluationCost: number | null;
  datasetAlias: string | null;
  evaluatorCollectionName: string | null;
  actionName: string | null;
}

export interface PromptCommitTestRunList {
  testRuns: PromptCommitTestRun[];
  totalTestRuns: number;
  page: number;
  pageSize: number;
}

export const PullRequestStatus = {
  OPEN: "OPEN",
  MERGED: "MERGED",
  CLOSED: "CLOSED",
} as const;
export type PullRequestStatus =
  (typeof PullRequestStatus)[keyof typeof PullRequestStatus];

export interface PromptPullRequestSummary {
  id: string;
  title: string;
  status: PullRequestStatus;
  sourceBranchId: string;
  targetBranchId: string;
  createdBy: UserReference | null;
  createdAt: string;
  mergedAt: string | null;
}

export interface PromptPullRequest extends PromptPullRequestSummary {
  description: string | null;
  mergedBy: UserReference | null;
  mergeCommit: PromptCommit | null;
  updatedAt: string;
}

export interface PromptPullRequestList {
  pullRequests: PromptPullRequestSummary[];
  totalPullRequests: number;
  page: number;
  pageSize: number;
}

export const PromptActionTrigger = {
  /** A new commit on any branch. */
  COMMIT: "COMMIT",
  /** A version being released. */
  VERSION: "VERSION",
  /** A branch being merged into `main`. */
  MERGE: "MERGE",
  /** A pull request being opened. */
  PULL_REQUEST: "PULL_REQUEST",
} as const;
export type PromptActionTrigger =
  (typeof PromptActionTrigger)[keyof typeof PromptActionTrigger];

export interface PromptActionParams {
  name: string;
  triggers: PromptActionTrigger[];
  /** The alias of the dataset to test on. */
  dataset?: string | null;
  /** The name of the evaluator collection to score with. */
  evaluatorCollection?: string | null;
  /** The golden field that fills each of the prompt's variables. */
  variableMapping?: Record<string, string> | null;
  /** Defaults to true. */
  enabled?: boolean;
}

/** An evaluation that runs whenever one of `triggers` happens to the prompt. */
export interface PromptAction {
  id: string;
  name: string;
  triggers: PromptActionTrigger[];
  enabled: boolean;
  datasetId: string | null;
  evaluatorCollectionId: string | null;
  variableMapping: Record<string, string> | null;
  createdAt: string;
  updatedAt: string;
}

/** As the API has it, with the evaluation in a field of its own. */
export interface RawPromptAction
  extends Pick<PromptAction, "id" | "enabled" | "createdAt" | "updatedAt"> {
  trigger: PromptActionTrigger[];
  evalTask: Pick<
    PromptAction,
    "name" | "datasetId" | "evaluatorCollectionId" | "variableMapping"
  >;
}

export function promptActionFrom(raw: RawPromptAction): PromptAction {
  const { id, enabled, createdAt, updatedAt, trigger, evalTask } = raw;
  const { name, datasetId, evaluatorCollectionId, variableMapping } = evalTask;
  return {
    id,
    name,
    triggers: trigger,
    enabled,
    datasetId,
    evaluatorCollectionId,
    variableMapping,
    createdAt,
    updatedAt,
  };
}
