// `deepeval link-ci`: open a pull request that runs `deepeval test run` with
// GitHub Actions. The TS counterpart of `deepeval/cli/link_ci/command.py`.

import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import {
  COMMIT_MESSAGE,
  CONFIDENT_API_KEY_SECRET,
  DEFAULT_JUDGE_SECRET,
  TEST_RUN_COMMAND,
  WORKFLOW_PATH,
} from "@/cli/link-ci/constants";
import {
  existsOnRef,
  findDefaultBranch,
  findGhTokenVariable,
  findGitHubRepository,
  findRepositoryRoot,
  fullName,
  isGhInstalled,
  isGhLoggedIn,
  LinkCiError,
  listFilesOnRef,
  listLocalFiles,
  listRemoteBranches,
  loginGh,
  readOnRef,
  readWorkflowsOnRef,
  repositoryUrl,
  runGh,
  runGit,
  type GitHubRepository,
} from "@/cli/link-ci/git";
import { loadInvocation } from "@/cli/link-ci/invocation";
import {
  chooseKeys,
  joinNames,
  localApiKeys,
  planSecrets,
  setSecrets,
  type SecretPlan,
} from "@/cli/link-ci/secrets";
import {
  buildWorkflow,
  detectNodeProject,
  directoriesUpTo,
  shellJoin,
} from "@/cli/link-ci/workflow";
import { prompt } from "@/cli/utils";
import { getSettings } from "@/config/settings";
import { HIDDEN_DIR } from "@/constants";
import { getBaseApiUrl } from "@/confident/api";

export interface LinkCiOptions {
  path?: string;
  yes: boolean;
  branch: string;
}

const LOCAL_HOSTS = ["localhost", "127.0.0.1", "0.0.0.0", "[::1]"];

export function isLocalUrl(url: string): boolean {
  try {
    return LOCAL_HOSTS.includes(new URL(url).hostname);
  } catch {
    return false;
  }
}

export function isInteractive(): boolean {
  return Boolean(process.stdin.isTTY && process.stdout.isTTY);
}

export async function confirm(message: string, yes: boolean): Promise<boolean> {
  if (yes) return true;
  const answer = (await prompt(`? ${message} [Y/n] `)).toLowerCase();
  return answer === "" || answer === "y" || answer === "yes";
}

/** Settings CI needs to upload to the same place as this machine. */
export function forwardedEnv(): Record<string, string> {
  const { CONFIDENT_BASE_URL, CONFIDENT_REGION } = getSettings();
  const env: Record<string, string> = {};
  if (CONFIDENT_BASE_URL && isLocalUrl(CONFIDENT_BASE_URL)) {
    console.log(
      `⚠ CONFIDENT_BASE_URL is ${CONFIDENT_BASE_URL}, which GitHub Actions can't reach, so the workflow leaves it out and CI uploads to Confident AI's hosted backend. ` +
        "Set CONFIDENT_BASE_URL to a URL CI can reach to use your own backend.",
    );
  } else if (CONFIDENT_BASE_URL) {
    env.CONFIDENT_BASE_URL = CONFIDENT_BASE_URL;
  }
  if (CONFIDENT_REGION) env.CONFIDENT_REGION = CONFIDENT_REGION;
  return env;
}

/** `npx deepeval` can't run what isn't installed, and `vitest` runs the tests. */
function missingPackages(root: string, cwd: string, ref: string): string[] {
  const installed = new Set<string>();
  for (const directory of directoriesUpTo(cwd, root)) {
    const file = path.posix.join(relativeTo(root, directory), "package.json");
    try {
      const manifest = JSON.parse(readOnRef(root, ref, file) ?? "{}");
      for (const field of ["dependencies", "devDependencies"])
        Object.keys(manifest[field] ?? {}).forEach((name) =>
          installed.add(name),
        );
    } catch {
      // Not valid JSON on that branch.
    }
  }
  return ["deepeval", "vitest"].filter((name) => !installed.has(name));
}

export function relativeTo(root: string, target: string): string {
  return path.relative(root, target).split(path.sep).join("/");
}

/** Where `testPath` is. A link stays a link, but not the folders it's in. */
function resolveNamed(cwd: string, testPath: string): string {
  const given = path.resolve(cwd, testPath);
  return path.join(fs.realpathSync(path.dirname(given)), path.basename(given));
}

/** The same path for CI, which has the repository somewhere else, on Linux. */
function pathInCi(cwd: string, testPath: string): string {
  if (!path.isAbsolute(testPath)) return testPath.split(path.sep).join("/");
  return relativeTo(cwd, resolveNamed(cwd, testPath)) || ".";
}

/** Files of `testPath` that aren't on the default branch yet. */
function uncommittedFiles(
  root: string,
  cwd: string,
  ref: string,
  testPath: string,
): string[] {
  const absolute = fs.realpathSync(path.resolve(cwd, testPath));
  const relative = relativeTo(root, absolute);
  if (relative.startsWith(".."))
    throw new LinkCiError(`${testPath} is outside the repository at ${root}.`);
  if (fs.statSync(absolute).isFile()) {
    // CI runs the path as it was given, so a link is needed as well as its target.
    const named = relativeTo(root, resolveNamed(cwd, testPath));
    const missing = [...new Set([named, relative])].filter(
      (file) => !file.startsWith("..") && !existsOnRef(root, ref, file),
    );
    const secret = missing.find(isPrivate);
    if (secret)
      throw new LinkCiError(
        `${testPath} would add ${secret} to the pull request, which can hold your keys. Pass the path of your tests instead.`,
      );
    return missing;
  }
  const onRef = listFilesOnRef(root, ref, relative);
  // In a folder that's there already, what else is new may not be about tests.
  const isWanted = (file: string) =>
    !isPrivate(file) && (onRef.size === 0 || TEST_FILE.test(file));
  // One listed twice is in the middle of a merge.
  return [...new Set(listLocalFiles(root, relative))].filter(
    (file) =>
      !onRef.has(file) && isWanted(file) && isPresent(path.join(root, file)),
  );
}

const TEST_FILE = /\.(test|spec)\.[cm]?[jt]sx?$/;

/** Where keys are kept, by `deepeval login` or by other tools. */
const PRIVATE_FILES = [
  /^\.(deepeval|aws|ssh|gnupg)$/,
  /^\.env(rc)?($|\.)/,
  /^\.(npmrc|netrc|pypirc|git-credentials)$/,
  /^id_(rsa|dsa|ecdsa|ed25519)$/,
  /\.(pem|key|p12|pfx|keystore|jks)$/i,
  /^(credentials|service[-_]?account.*|client_secret.*)\.json$/i,
];

/** Never pushed, even when git doesn't ignore it. */
function isPrivate(file: string): boolean {
  return (
    `/${file}/`.includes(`/${HIDDEN_DIR}/`) ||
    file
      .split("/")
      .some((part) => PRIVATE_FILES.some((pattern) => pattern.test(part)))
  );
}

/** Whether something is there, even a link to nothing. */
function isPresent(file: string): boolean {
  return fs.lstatSync(file, { throwIfNoEntry: false }) !== undefined;
}

/**
 * Copy a file as git would commit it. A link stays a link, as what it points to
 * could be a private file from outside the repository.
 */
function copyForCommit(from: string, to: string): void {
  if (fs.lstatSync(from).isSymbolicLink())
    fs.symlinkSync(fs.readlinkSync(from), to);
  else fs.copyFileSync(from, to);
}

function findOpenPullRequest(
  repository: GitHubRepository,
  branch: string,
): string | undefined {
  if (!isGhInstalled() || !isGhLoggedIn(repository.host)) return undefined;
  const { ok, stdout } = runGh([
    "pr",
    "list",
    "--repo",
    `${repository.host}/${fullName(repository)}`,
    "--head",
    branch,
    "--state",
    "open",
    "--json",
    "url",
    "--jq",
    ".[].url",
  ]);
  return ok ? stdout.split(/\s+/)[0] || undefined : undefined;
}

export function assertBranchAvailable(
  root: string,
  repository: GitHubRepository,
  branch: string,
): void {
  try {
    runGit(["check-ref-format", `refs/heads/${branch}`], root);
  } catch {
    throw new LinkCiError(`'${branch}' isn't a valid name for a branch.`);
  }
  const taken = listRemoteBranches(root);
  if (!taken.has(branch)) return;
  let suffix = 2;
  while (taken.has(`${branch}-${suffix}`)) suffix++;
  const alternative = `for example --branch ${branch}-${suffix}`;
  const pullRequest = findOpenPullRequest(repository, branch);
  throw new LinkCiError(
    pullRequest
      ? `The branch ${branch} already exists on origin, with the open pull request ${pullRequest}. Merge or close it, or pass another branch, ${alternative}.`
      : `The branch ${branch} already exists on origin. Delete it if it's left over from an earlier run, or pass another branch, ${alternative}.`,
  );
}

export async function canUseGh({ host }: GitHubRepository, yes: boolean) {
  if (!isGhInstalled()) {
    console.log(
      "» Install the GitHub CLI (https://cli.github.com) and run `gh auth login` to let link-ci set your secrets and open the pull request itself.",
    );
    return false;
  }
  if (isGhLoggedIn(host)) return true;
  const variable = findGhTokenVariable(host);
  if (variable)
    throw new LinkCiError(
      `gh couldn't sign in to ${host} with the ${variable} in your environment, which it uses ahead of your own login. deepeval also loads the .env files in this directory, so it may come from one. Unset or replace ${variable}, then run this again.`,
    );
  if (
    !yes &&
    isInteractive() &&
    (await confirm(
      `The GitHub CLI isn't logged in to ${host}. Log in now?`,
      false,
    ))
  ) {
    loginGh(host);
    return isGhLoggedIn(host);
  }
  return false;
}

export interface Changes {
  /** The content of each file to write, by its path. */
  generated: Record<string, string>;
  /** Files to add as they are here. */
  localFiles: string[];
  commitMessage: string;
}

/**
 * Commit and push from a temporary worktree of the default branch, so the
 * user's own branch, index and uncommitted work aren't touched.
 */
function pushBranch(
  root: string,
  defaultBranch: string,
  branch: string,
  { generated, localFiles, commitMessage }: Changes,
): void {
  const parent = fs.mkdtempSync(path.join(os.tmpdir(), "deepeval-link-ci-"));
  const worktree = path.join(parent, "worktree");
  const destination = (relative: string) => {
    const file = path.join(worktree, relative);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    return file;
  };
  try {
    runGit(
      ["worktree", "add", "--detach", worktree, `origin/${defaultBranch}`],
      root,
    );
    for (const [file, content] of Object.entries(generated))
      fs.writeFileSync(destination(file), content, "utf-8");
    for (const file of localFiles)
      copyForCommit(path.join(root, file), destination(file));
    runGit(["add", "--", ...changedFiles(generated, localFiles)], worktree);
    runGit(["commit", "-m", commitMessage], worktree);
    runGit(["push", "origin", `HEAD:refs/heads/${branch}`], worktree);
  } finally {
    try {
      runGit(["worktree", "remove", "--force", worktree], root);
    } catch {
      // It was never added.
    }
    fs.rmSync(parent, { recursive: true, force: true });
  }
}

function pullRequestBody(command: string, defaultBranch: string): string {
  return [
    `Runs \`${command}\` with GitHub Actions on every pull request and on every push to \`${defaultBranch}\`. A failing test fails the check, and each run is listed under this repository on Confident AI's CI/CD page.`,
    "",
    "Before merging:",
    "- Make sure the tests call your app to produce `actualOutput`. A hard-coded `actualOutput` is scored the same way on every run, so it can't catch a regression.",
    "- Add any other keys your app needs as repository secrets and to the workflow's `env`.",
    "- Check that `deepeval` and `vitest` are in your `package.json`.",
    "",
    "Pull requests from forks don't get repository secrets, so their runs aren't uploaded to Confident AI.",
  ].join("\n");
}

/** The repository in this directory, which has to be on GitHub. */
export function findRepository(): {
  cwd: string;
  root: string;
  repository: GitHubRepository;
} {
  const cwd = fs.realpathSync(process.cwd());
  const root = findRepositoryRoot(cwd);
  if (!root)
    throw new LinkCiError(
      "Run `deepeval link-ci` inside the git repository your tests live in.",
    );
  const repository = findGitHubRepository(root);
  if (!repository)
    throw new LinkCiError(
      "The `origin` remote of this repository isn't on GitHub. `deepeval link-ci` only sets up GitHub Actions for now.",
    );
  return { cwd, root, repository };
}

export function fetchDefaultBranch(root: string): {
  defaultBranch: string;
  ref: string;
} {
  const defaultBranch = findDefaultBranch(root);
  // Spelled out, as a clone of a single branch doesn't track any other.
  runGit(
    [
      "fetch",
      "origin",
      `+refs/heads/${defaultBranch}:refs/remotes/origin/${defaultBranch}`,
    ],
    root,
  );
  return { defaultBranch, ref: `origin/${defaultBranch}` };
}

export function secretsFor(localKeys: Record<string, string>): string[] {
  const judgeKeys = Object.keys(localKeys)
    .filter((name) => name !== CONFIDENT_API_KEY_SECRET)
    .sort();
  return [
    CONFIDENT_API_KEY_SECRET,
    ...(judgeKeys.length ? judgeKeys : [DEFAULT_JUDGE_SECRET]),
  ];
}

const changedFiles = (
  generated: Record<string, string>,
  localFiles: string[],
) => [...Object.keys(generated), ...localFiles];

export interface PullRequest extends Changes {
  root: string;
  repository: GitHubRepository;
  defaultBranch: string;
  branch: string;
  body: string;
  useGh: boolean;
  /** Secrets the user still has to add. */
  missingSecrets: string[];
}

/** Returns its URL, or `undefined` when it's up to the user to open it. */
export function openPullRequest(request: PullRequest): string | undefined {
  const { root, repository, defaultBranch, branch } = request;
  pushBranch(root, defaultBranch, branch, request);
  console.log(
    `✓ Pushed ${joinNames(changedFiles(request.generated, request.localFiles))} to ${branch}`,
  );

  let url: string | undefined;
  if (request.useGh) {
    const created = runGh([
      "pr",
      "create",
      "--repo",
      `${repository.host}/${fullName(repository)}`,
      "--base",
      defaultBranch,
      "--head",
      branch,
      "--title",
      request.commitMessage,
      "--body",
      request.body,
    ]);
    if (created.ok) url = created.stdout.trim().split("\n").at(-1);
  }

  if (request.missingSecrets.length)
    console.log(
      `\n⚠ Add ${request.missingSecrets.join(", ")} as repository secrets before the first run:\n   ${repositoryUrl(repository)}/settings/secrets/actions`,
    );
  console.log(
    url
      ? `\n🎉 One step to go: merge the pull request.\n   ${url}`
      : `\n🎉 One step to go: open the pull request and merge it.\n   ${repositoryUrl(repository)}/compare/${defaultBranch}...${branch}?expand=1`,
  );
  return url;
}

/** Returns the ones the user still has to add. */
export function applySecrets(
  repository: GitHubRepository,
  secrets: SecretPlan,
): string[] {
  const failed = setSecrets(repository, secrets.values);
  const set = Object.keys(secrets.values).filter(
    (name) => !failed.includes(name),
  );
  if (set.length)
    console.log(`✓ Set ${joinNames(set)} on ${fullName(repository)}`);
  return [...secrets.missing, ...failed];
}

export async function linkCi(options: LinkCiOptions): Promise<void> {
  const { yes, branch } = options;
  const { cwd, root, repository } = findRepository();
  const invocation = options.path
    ? { paths: [options.path], flags: [] }
    : loadInvocation();
  if (!invocation)
    throw new LinkCiError(
      "No test run found in this directory. Run `npx deepeval test run <path>` first, or pass the path: `npx deepeval link-ci <path>`.",
    );
  for (const testPath of invocation.paths)
    if (!fs.existsSync(path.resolve(cwd, testPath)))
      throw new LinkCiError(`${testPath} doesn't exist in ${cwd}.`);

  const { defaultBranch, ref } = fetchDefaultBranch(root);
  const workflows = readWorkflowsOnRef(root, ref);
  const existing = [...workflows].find(
    ([file, content]) =>
      file === WORKFLOW_PATH || content.includes(TEST_RUN_COMMAND),
  );
  if (existing) {
    console.log(
      `✓ ${existing[0]} on ${defaultBranch} already runs \`${TEST_RUN_COMMAND}\` in GitHub Actions, so there's nothing to set up.`,
    );
    return;
  }
  assertBranchAvailable(root, repository, branch);

  const localKeys = localApiKeys();
  let secretNames = secretsFor(localKeys);
  const testRunArgs = [
    ...invocation.paths.map((testPath) => pathInCi(cwd, testPath)),
    ...invocation.flags,
  ];
  const command = `npx ${TEST_RUN_COMMAND} ${shellJoin(testRunArgs)}`;
  const uploadUrl = getBaseApiUrl();

  console.log(`\n🔗 Setting up GitHub Actions for ${fullName(repository)}\n`);
  console.log(`   Runs        ${command}`);
  console.log(
    `   On          every pull request, and every push to ${defaultBranch}`,
  );
  console.log(
    `   Uploads to  ${isLocalUrl(uploadUrl) ? "Confident AI's hosted backend" : uploadUrl}`,
  );
  console.log(`   Workflow    ${WORKFLOW_PATH}`);
  console.log(`   Secrets     ${secretNames.join(", ")}\n`);
  const env = forwardedEnv();
  const missing = missingPackages(root, cwd, ref);
  if (missing.length)
    console.log(
      `⚠ The package.json on ${defaultBranch} doesn't list ${joinNames(missing)}. CI fails until ${missing.length === 1 ? "it's" : "they're"} added as dev dependencies there, with the lockfile.`,
    );

  const useGh = await canUseGh(repository, yes);
  let localFiles = [
    ...new Set(
      invocation.paths.flatMap((testPath) =>
        uncommittedFiles(root, cwd, ref, testPath),
      ),
    ),
  ];
  if (
    localFiles.length &&
    !(await confirm(
      `${joinNames(localFiles)} ${localFiles.length === 1 ? "is" : "are"} not on ${defaultBranch} yet, so CI can't run ${localFiles.length === 1 ? "it" : "them"}. Add to the pull request?`,
      yes,
    ))
  ) {
    console.log(
      `⚠ Leaving ${joinNames(localFiles)} out. CI fails until they're on ${defaultBranch}.`,
    );
    localFiles = [];
  }
  if (yes && localFiles.length)
    console.log(`» Adding ${joinNames(localFiles)} to the pull request.`);
  secretNames = await chooseKeys(secretNames, localKeys, yes);
  const secrets = await planSecrets(repository, secretNames, localKeys, {
    useGh,
    yes,
    workflows,
    confirm: (message) => confirm(message, yes),
  });

  // Every question has been answered. From here on, GitHub is changed.
  const missingSecrets = applySecrets(repository, secrets);
  const workflow = buildWorkflow({
    defaultBranch,
    project: detectNodeProject(cwd, root),
    testRunArgs,
    secretSources: secrets.sources,
    env,
    workingDirectory: relativeTo(root, cwd),
  });
  openPullRequest({
    root,
    repository,
    defaultBranch,
    branch,
    generated: { [WORKFLOW_PATH]: workflow },
    localFiles,
    commitMessage: COMMIT_MESSAGE,
    body: pullRequestBody(command, defaultBranch),
    useGh,
    missingSecrets,
  });
  console.log(
    "\n   Then every pull request runs your tests, and each run shows on Confident AI's CI/CD page.",
  );
}

/**
 * One line after a local `deepeval test run`, until a workflow in the repository
 * runs it. Silent in scripts, and outside a GitHub repository.
 */
export function printLinkCiHint(): void {
  try {
    if (!isInteractive()) return;
    const root = findRepositoryRoot(process.cwd());
    if (!root || !findGitHubRepository(root)) return;
    const directory = path.join(root, ".github", "workflows");
    const files = fs.existsSync(directory) ? fs.readdirSync(directory) : [];
    const runsAlready = files.some(
      (file) =>
        /\.ya?ml$/.test(file) &&
        (file === path.basename(WORKFLOW_PATH) ||
          fs
            .readFileSync(path.join(directory, file), "utf-8")
            .includes(TEST_RUN_COMMAND)),
    );
    if (runsAlready) return;
  } catch {
    return;
  }
  console.log(
    "\n» Run `npx deepeval link-ci` to run these tests on every pull request with GitHub Actions.",
  );
}
