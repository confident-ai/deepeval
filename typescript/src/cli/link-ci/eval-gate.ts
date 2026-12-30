// `deepeval link-ci --dataset`: open a pull request that has Confident AI score
// the app on a dataset, rather than one that runs its tests.

import * as fs from "fs";
import * as path from "path";
import {
  applySecrets,
  assertBranchAvailable,
  canUseGh,
  confirm,
  fetchDefaultBranch,
  findRepository,
  forwardedEnv,
  isLocalUrl,
  openPullRequest,
  relativeTo,
  secretsFor,
} from "@/cli/link-ci/command";
import {
  CONFIDENT_API_KEY_SECRET,
  EVAL_GATE_ACTION,
  EVAL_GATE_COMMIT_MESSAGE,
  EVAL_GATE_ENTRYPOINT,
  EVAL_GATE_ENTRYPOINT_PATH,
  EVAL_GATE_ENTRYPOINTS,
  EVAL_GATE_PYTHON_ENTRYPOINT,
  EVAL_GATE_RUN_SIGNATURE,
  EVAL_GATE_WORKFLOW_PATH,
  MULTI_TURN_EVAL_GATE_ENTRYPOINT,
  MULTI_TURN_EVAL_GATE_PYTHON_RUN_SIGNATURE,
  MULTI_TURN_EVAL_GATE_RUN_SIGNATURE,
} from "@/cli/link-ci/constants";
import {
  existsOnRef,
  fullName,
  LinkCiError,
  readWorkflowsOnRef,
  runGh,
  type GitHubRepository,
} from "@/cli/link-ci/git";
import {
  chooseKeys,
  joinNames,
  localApiKeys,
  planSecrets,
} from "@/cli/link-ci/secrets";
import {
  buildEvalGateWorkflow,
  detectNodeProject,
} from "@/cli/link-ci/workflow";
import { Api, Endpoints, getBaseApiUrl, HttpMethods } from "@/confident/api";
import { callApi } from "@/confident/v2";

export interface EvalGateOptions {
  /** Its alias. */
  dataset?: string;
  datasetVersion?: string;
  evaluatorCollection?: string;
  yes: boolean;
  branch: string;
}

export async function linkEvalGate(options: EvalGateOptions): Promise<void> {
  const { yes, branch } = options;
  if (options.datasetVersion && !options.dataset)
    throw new LinkCiError(
      "--dataset-version pins a version of the dataset you pass with --dataset. Pass --dataset too.",
    );
  if (!process.env.CONFIDENT_API_KEY)
    throw new LinkCiError(
      "Log in to Confident AI first with `npx deepeval login`, so link-ci can connect this repository to your project.",
    );
  const baseUrl = getBaseApiUrl();
  if (isLocalUrl(baseUrl))
    throw new LinkCiError(
      `Confident AI's API is ${baseUrl} here, which GitHub Actions can't reach. Set CONFIDENT_BASE_URL to a URL CI can reach (for example a tunnel to your local backend) and run this again.`,
    );

  const { cwd, root, repository } = findRepository();
  if (!(await canUseGh(repository, yes)))
    throw new LinkCiError(
      `Connecting a dataset or evaluator collection needs the GitHub CLI to look up ${fullName(repository)}. Install it from https://cli.github.com, run \`gh auth login --hostname ${repository.host}\`, then run this again.`,
    );
  const { defaultBranch, ref } = fetchDefaultBranch(root);
  const connection = new RepositoryConnection(
    repository,
    findRepositoryId(repository),
    defaultBranch,
    options,
  );

  const workflows = readWorkflowsOnRef(root, ref);
  const existing = [...workflows].find(
    ([file, content]) =>
      file === EVAL_GATE_WORKFLOW_PATH || content.includes(EVAL_GATE_ACTION),
  );
  if (existing) {
    const { link, isMultiTurn } = await connection.save();
    console.log(
      `✓ ${existing[0]} on ${defaultBranch} already runs Confident AI's eval gate, so there's nothing to push. Its settings are on Confident AI's CI/CD page:`,
    );
    printLink(link);
    if (isMultiTurn) printMultiTurnSignature(findEntrypoint(root, ref));
    return;
  }
  assertBranchAvailable(root, repository, branch);
  await connection.assertAvailable();

  const localKeys = localApiKeys();
  let secretNames = secretsFor(localKeys);
  printPlan(options, { repository, defaultBranch, baseUrl, secretNames });
  const { entrypoint, isNew, localFiles } = await planEntrypoint(
    root,
    ref,
    defaultBranch,
    yes,
  );
  secretNames = await chooseKeys(secretNames, localKeys, yes);
  const secrets = await planSecrets(repository, secretNames, localKeys, {
    useGh: true,
    yes,
    workflows,
    confirm: (message) => confirm(message, yes),
  });

  // Every question has been answered. From here on, things are changed.
  const { link, isMultiTurn } = await connection.save();
  console.log(`✓ Connected ${fullName(repository)} to Confident AI`);
  const missingSecrets = applySecrets(repository, secrets);
  const { [CONFIDENT_API_KEY_SECRET]: apiKeySecret, ...secretSources } =
    secrets.sources;
  const workflow = buildEvalGateWorkflow({
    defaultBranch,
    project: detectNodeProject(cwd, root),
    baseUrl,
    apiKeySecret,
    secretSources,
    env: forwardedEnv(),
    workingDirectory: relativeTo(root, cwd),
  });
  const pullRequest = openPullRequest({
    root,
    repository,
    defaultBranch,
    branch,
    generated: {
      [EVAL_GATE_WORKFLOW_PATH]: workflow,
      ...(isNew && {
        [entrypoint]: isMultiTurn
          ? MULTI_TURN_EVAL_GATE_ENTRYPOINT
          : EVAL_GATE_ENTRYPOINT,
      }),
    },
    localFiles,
    commitMessage: EVAL_GATE_COMMIT_MESSAGE,
    body: pullRequestBody(defaultBranch, entrypoint, isMultiTurn),
    useGh: true,
    missingSecrets,
  });
  await connection.recordPullRequest(pullRequest);

  console.log(
    `   Then every pull request is scored on your dataset against the latest run on ${defaultBranch}. The first push to ${defaultBranch} sets that baseline.`,
  );
  if (isNew)
    console.log(
      `» Implement ${runSignature(isMultiTurn)} in ${entrypoint} so it calls your app.`,
    );
  else if (isMultiTurn) printMultiTurnSignature(entrypoint);
  const unset = [
    ...(options.dataset ? [] : ["a dataset"]),
    ...(options.evaluatorCollection ? [] : ["an evaluator collection"]),
  ];
  console.log(
    unset.length
      ? `⚠ Choose ${joinNames(unset)} for this repository on Confident AI's CI/CD page, or the gate has nothing to run:`
      : "» Change the dataset, evaluator collection or tolerance on Confident AI's CI/CD page:",
  );
  printLink(link);
}

const printLink = (link: string | undefined) => {
  if (link) console.log(`   ${link}`);
};

const runSignature = (isMultiTurn: boolean) =>
  isMultiTurn ? MULTI_TURN_EVAL_GATE_RUN_SIGNATURE : EVAL_GATE_RUN_SIGNATURE;

/** For a `run()` that's there already, which can be a single-turn one. */
function printMultiTurnSignature(
  entrypoint: string = EVAL_GATE_ENTRYPOINT_PATH,
): void {
  const signature =
    entrypoint === EVAL_GATE_PYTHON_ENTRYPOINT
      ? MULTI_TURN_EVAL_GATE_PYTHON_RUN_SIGNATURE
      : MULTI_TURN_EVAL_GATE_RUN_SIGNATURE;
  console.log(
    `⚠ The dataset is multi-turn, so ${entrypoint} needs ${signature} to follow the conversation. Check yours before the next run.`,
  );
}

function printPlan(
  options: EvalGateOptions,
  plan: {
    repository: GitHubRepository;
    defaultBranch: string;
    baseUrl: string;
    secretNames: string[];
  },
): void {
  const later = "choose it on the CI/CD page";
  const dataset = options.dataset
    ? `${options.dataset} (${options.datasetVersion ?? "latest version"})`
    : later;
  console.log(
    `\n🔗 Setting up Confident AI's eval gate for ${fullName(plan.repository)}\n`,
  );
  console.log(`   Dataset               ${dataset}`);
  console.log(
    `   Evaluator collection  ${options.evaluatorCollection ?? later}`,
  );
  console.log(
    `   On                    every pull request into ${plan.defaultBranch}, scored against the latest run on ${plan.defaultBranch}`,
  );
  console.log(`   Uploads to            ${plan.baseUrl}`);
  console.log(`   Workflow              ${EVAL_GATE_WORKFLOW_PATH}`);
  console.log(`   Secrets               ${plan.secretNames.join(", ")}\n`);
}

/** The one on the default branch that the check runs. */
const findEntrypoint = (root: string, ref: string) =>
  [EVAL_GATE_PYTHON_ENTRYPOINT, ...EVAL_GATE_ENTRYPOINTS].find((file) =>
    existsOnRef(root, ref, file),
  );

/** The file with the user's `run()`, which is new when there is none. */
async function planEntrypoint(
  root: string,
  ref: string,
  defaultBranch: string,
  yes: boolean,
): Promise<{ entrypoint: string; isNew: boolean; localFiles: string[] }> {
  const existing = findEntrypoint(root, ref);
  if (existing === EVAL_GATE_PYTHON_ENTRYPOINT)
    throw new LinkCiError(
      `${EVAL_GATE_PYTHON_ENTRYPOINT} is already on ${defaultBranch}, and the check runs it instead of a TypeScript one. Set it up with the Python \`deepeval link-ci\`, or remove that file first.`,
    );
  if (existing) return { entrypoint: existing, isNew: false, localFiles: [] };
  const local = EVAL_GATE_ENTRYPOINTS.find((file) =>
    fs.existsSync(path.join(root, file)),
  );
  if (!local)
    return {
      entrypoint: EVAL_GATE_ENTRYPOINT_PATH,
      isNew: true,
      localFiles: [],
    };
  const isIncluded = await confirm(
    `${local} is not on ${defaultBranch} yet, so CI can't run it. Add it to the pull request?`,
    yes,
  );
  if (!isIncluded)
    console.log(
      `⚠ Leaving ${local} out. CI fails until it's on ${defaultBranch}.`,
    );
  return {
    entrypoint: local,
    isNew: false,
    localFiles: isIncluded ? [local] : [],
  };
}

function findRepositoryId(repository: GitHubRepository): number {
  const { ok, stdout } = runGh([
    "api",
    `repos/${fullName(repository)}`,
    "--jq",
    ".id",
    ...(repository.host === "github.com"
      ? []
      : ["--hostname", repository.host]),
  ]);
  const id = stdout.trim();
  if (!ok || !/^\d+$/.test(id))
    throw new LinkCiError(
      `Couldn't look up ${fullName(repository)} on ${repository.host} with gh. Check that you're logged in to an account that can see it.`,
    );
  return Number(id);
}

/** The repository on Confident AI, where its dataset and evaluators are set. */
class RepositoryConnection {
  private readonly api = new Api();

  constructor(
    private readonly repository: GitHubRepository,
    private readonly repositoryId: number,
    private readonly defaultBranch: string,
    private readonly options: EvalGateOptions,
  ) {}

  /** Not if it's managed through the GitHub App, on the platform. */
  async assertAvailable(): Promise<void> {
    const { data } = await this.call<{ source?: string } | null>(() =>
      callApi(this.api, {
        method: HttpMethods.GET,
        endpoint: Endpoints.EVAL_GATE_REPOSITORY_ENDPOINT,
        path: { repoId: String(this.repositoryId) },
      }),
    );
    if (data?.source === "INTEGRATION")
      throw new LinkCiError(
        `${fullName(this.repository)} is connected to this project through the GitHub App. Change its dataset and evaluator collection on Confident AI's CI/CD page.`,
      );
  }

  /** Returns a link to its page, and whether its dataset is multi-turn. */
  async save(
    pullRequestNumber?: number,
  ): Promise<{ link?: string; isMultiTurn: boolean }> {
    const { data, link } = await this.call<{ multiTurn?: boolean } | null>(() =>
      callApi(this.api, {
        method: HttpMethods.POST,
        endpoint: Endpoints.EVAL_GATE_REPOSITORIES_ENDPOINT,
        body: {
          repoId: this.repositoryId,
          owner: this.repository.owner,
          name: this.repository.name,
          defaultBranch: this.defaultBranch,
          datasetAlias: this.options.dataset,
          datasetVersion: this.options.datasetVersion,
          evaluatorCollection: this.options.evaluatorCollection,
          linkPullRequestNumber: pullRequestNumber,
        },
      }),
    );
    return { link: link ?? undefined, isMultiTurn: data?.multiTurn === true };
  }

  /** So its page can show it until there's a baseline. Works without as well. */
  async recordPullRequest(url: string | undefined): Promise<void> {
    const number = /\/pull\/(\d+)/.exec(url ?? "")?.[1];
    if (!number) return;
    try {
      await this.save(Number(number));
    } catch {
      // Nothing depends on it.
    }
  }

  private async call<T>(
    send: () => Promise<{ data: T; link?: string | null }>,
  ): Promise<{ data: T; link?: string | null }> {
    try {
      return await send();
    } catch (error) {
      throw new LinkCiError(
        `Confident AI couldn't connect ${fullName(this.repository)}: ${(error as Error).message}`,
      );
    }
  }
}

function pullRequestBody(
  defaultBranch: string,
  entrypoint: string,
  isMultiTurn: boolean,
): string {
  const run = `\`${runSignature(isMultiTurn)}\` in \`${entrypoint}\``;
  const [calls, outputs, output] = isMultiTurn
    ? ["simulates a conversation with", "conversations", "reply"]
    : ["calls", "outputs", "output"];
  return [
    `Adds Confident AI's eval gate (\`${EVAL_GATE_WORKFLOW_PATH}\`). On every pull request into \`${defaultBranch}\` it ${calls} ${run} for each golden in the repository's dataset, Confident AI scores the ${outputs} with the repository's evaluator collection, and the pull request is compared against the latest run on \`${defaultBranch}\`. Every push to \`${defaultBranch}\` refreshes that baseline, and each run is listed under this repository on Confident AI's CI/CD page.`,
    "",
    "Before merging:",
    `- Implement ${run} so it calls your app and returns its ${output} as a string.`,
    "- Add the keys your app needs as repository secrets and to the job's `env`.",
    "- Check that the install step installs your app's dependencies.",
    "",
    "Pull requests from forks don't get repository secrets, so the gate can't run on them.",
  ].join("\n");
}
