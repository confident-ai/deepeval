// Builds the GitHub Actions workflow `deepeval link-ci` adds to a repository.

import * as fs from "fs";
import * as path from "path";
import {
  EVAL_GATE_ACTION,
  EVAL_GATE_NAME,
  TEST_RUN_COMMAND,
} from "@/cli/link-ci/constants";

/** The oldest Node `deepeval` runs on. */
const MINIMUM_NODE = 22;

export type PackageManager = "npm" | "pnpm" | "yarn" | "yarn-berry" | "bun";

export interface NodeProject {
  packageManager: PackageManager;
  /** Without one, there's nothing for a frozen install to follow. */
  hasLockfile: boolean;
  nodeVersion: string;
}

/** `directory`, then each of its parents up to `root`. */
export function directoriesUpTo(directory: string, root: string): string[] {
  const directories = [directory];
  while (directories[0] !== root) {
    const parent = path.dirname(directories[0]);
    if (parent === directories[0]) break;
    directories.unshift(parent);
  }
  return directories.reverse();
}

function readIfExists(file: string): string | undefined {
  try {
    return fs.readFileSync(file, "utf-8");
  } catch {
    return undefined;
  }
}

function detectPackageManager(
  directories: string[],
): Pick<NodeProject, "packageManager" | "hasLockfile"> {
  // In a monorepo, the lockfile is in a parent.
  for (const directory of directories) {
    const has = (name: string) => fs.existsSync(path.join(directory, name));
    if (has("pnpm-lock.yaml"))
      return { packageManager: "pnpm", hasLockfile: true };
    const yarnLock = readIfExists(path.join(directory, "yarn.lock"));
    if (yarnLock !== undefined) {
      const isBerry = yarnLock.includes("__metadata:");
      return {
        packageManager: isBerry ? "yarn-berry" : "yarn",
        hasLockfile: true,
      };
    }
    if (has("bun.lock") || has("bun.lockb"))
      return { packageManager: "bun", hasLockfile: true };
    if (has("package-lock.json") || has("npm-shrinkwrap.json"))
      return { packageManager: "npm", hasLockfile: true };
  }
  return { packageManager: "npm", hasLockfile: false };
}

function detectNodeVersion(directories: string[]): string {
  for (const directory of directories) {
    for (const name of [".nvmrc", ".node-version"]) {
      const version = readIfExists(path.join(directory, name))
        ?.trim()
        .replace(/^v/, "");
      if (!version || !/^\d+(\.\d+){0,2}$/.test(version)) continue;
      return parseInt(version, 10) < MINIMUM_NODE
        ? String(MINIMUM_NODE)
        : version;
    }
  }
  return process.versions.node.split(".")[0];
}

export function detectNodeProject(
  directory: string,
  root: string,
): NodeProject {
  const directories = directoriesUpTo(directory, root);
  return {
    ...detectPackageManager(directories),
    nodeVersion: detectNodeVersion(directories),
  };
}

interface PackageManagerSteps {
  /** Steps to add before installing. */
  setup: string[];
  install: string;
  run: string;
}

function stepsFor({
  packageManager,
  hasLockfile,
}: NodeProject): PackageManagerSteps {
  // Node 25 and later don't come with corepack.
  const corepack = [
    "      - run: npm install --global --force corepack && corepack enable",
  ];
  switch (packageManager) {
    case "pnpm":
      return {
        setup: corepack,
        install: "pnpm install --frozen-lockfile",
        run: "pnpm exec",
      };
    case "yarn":
      return {
        setup: corepack,
        install: "yarn install --frozen-lockfile",
        run: "yarn run",
      };
    case "yarn-berry":
      return {
        setup: corepack,
        install: "yarn install --immutable",
        run: "yarn run",
      };
    case "bun":
      return {
        setup: ["      - uses: oven-sh/setup-bun@v2"],
        install: "bun install --frozen-lockfile",
        run: "bunx",
      };
    case "npm":
      return {
        setup: [],
        install: hasLockfile ? "npm ci" : "npm install",
        run: "npx",
      };
  }
}

/** Quote for a POSIX shell, where needed. */
export function shellJoin(args: string[]): string {
  return args
    .map((arg) =>
      /^[\w@%+=:,./-]+$/.test(arg) ? arg : `'${arg.replace(/'/g, `'"'"'`)}'`,
    )
    .join(" ");
}

export interface WorkflowConfig {
  defaultBranch: string;
  project: NodeProject;
  testRunArgs: string[];
  /** Environment variable to the repository secret it's read from. */
  secretSources: Record<string, string>;
  env: Record<string, string>;
  /** Relative to the repository, or empty for its root. */
  workingDirectory: string;
}

function envLines({
  secretSources,
  env,
}: Pick<WorkflowConfig, "secretSources" | "env">): string[] {
  return [
    ...Object.entries(secretSources).map(
      ([name, source]) => `      ${name}: \${{ secrets.${source} }}`,
    ),
    ...Object.entries(env).map(
      ([name, value]) => `      ${name}: ${JSON.stringify(value)}`,
    ),
  ];
}

function setUpNode(project: NodeProject): string[] {
  return [
    "      - uses: actions/checkout@v4",
    "      - uses: actions/setup-node@v4",
    "        with:",
    `          node-version: ${JSON.stringify(project.nodeVersion)}`,
    ...stepsFor(project).setup,
    "      - name: Install dependencies",
  ];
}

export function buildEvalGateWorkflow(
  config: Omit<WorkflowConfig, "testRunArgs"> & {
    baseUrl: string;
    apiKeySecret: string;
  },
): string {
  const env = envLines(config);
  return [
    `name: ${EVAL_GATE_NAME}`,
    "",
    "on:",
    "  pull_request:",
    "  push:",
    `    branches: [${JSON.stringify(config.defaultBranch)}]`,
    "",
    "permissions:",
    "  contents: read",
    "",
    "jobs:",
    "  eval-gate:",
    "    runs-on: ubuntu-latest",
    ...(env.length ? ["    env:", ...env] : []),
    "    steps:",
    ...setUpNode(config.project),
    ...(config.workingDirectory
      ? [
          `        working-directory: ${JSON.stringify(config.workingDirectory)}`,
        ]
      : []),
    `        run: ${stepsFor(config.project).install}`,
    `      - name: ${EVAL_GATE_NAME}`,
    `        uses: ${EVAL_GATE_ACTION}@v1`,
    "        with:",
    `          base_url: ${JSON.stringify(config.baseUrl)}`,
    `          confident_api_key: \${{ secrets.${config.apiKeySecret} }}`,
    "",
  ].join("\n");
}

export function buildWorkflow(config: WorkflowConfig): string {
  const { install, run } = stepsFor(config.project);
  return [
    "name: DeepEval",
    "",
    "on:",
    "  pull_request:",
    "  push:",
    `    branches: [${JSON.stringify(config.defaultBranch)}]`,
    "",
    "permissions:",
    "  contents: read",
    "",
    "jobs:",
    "  deepeval:",
    `    name: ${TEST_RUN_COMMAND}`,
    "    runs-on: ubuntu-latest",
    "    env:",
    ...envLines(config),
    ...(config.workingDirectory
      ? [
          "    defaults:",
          "      run:",
          `        working-directory: ${JSON.stringify(config.workingDirectory)}`,
        ]
      : []),
    "    steps:",
    ...setUpNode(config.project),
    `        run: ${install}`,
    "      - name: Run deepeval tests",
    "        run: |",
    `          ${run} ${TEST_RUN_COMMAND} ${shellJoin(config.testRunArgs)}`,
    "",
  ].join("\n");
}
