import { execFileSync } from "child_process";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { linkCi } from "@/cli/link-ci/command";
import { linkEvalGate } from "@/cli/link-ci/eval-gate";
import { parseGitHubRemote } from "@/cli/link-ci/git";
import { loadInvocation, saveInvocation } from "@/cli/link-ci/invocation";
import { freeSecretName, workflowsUsingSecret } from "@/cli/link-ci/secrets";
import {
  buildWorkflow,
  detectNodeProject,
  shellJoin,
} from "@/cli/link-ci/workflow";
import { resetSettings } from "@/config/settings";
import { Api } from "@/confident/api";
import {
  getGitContext,
  linkTestRunToRepository,
} from "@/evaluate/test-run/github-actions";

const originalCwd = process.cwd();
const originalEnv = { ...process.env };
let directory: string;

const write = (file: string, content = "") => {
  const target = path.join(directory, file);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(target, content);
  return target;
};

beforeEach(() => {
  directory = fs.realpathSync(
    fs.mkdtempSync(path.join(os.tmpdir(), "link-ci-")),
  );
  process.chdir(directory);
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  jest.restoreAllMocks();
  process.chdir(originalCwd);
  process.env = { ...originalEnv };
  resetSettings();
  fs.rmSync(directory, { recursive: true, force: true });
});

describe("getGitContext", () => {
  const payload = {
    pull_request: {
      number: 17,
      head: { sha: "head-sha", ref: "feature" },
      base: { ref: "main" },
    },
    repository: { id: 4242, default_branch: "main" },
  };
  const env = (event: string, body: object, extra = {}) => ({
    GITHUB_ACTIONS: "true",
    GITHUB_REPOSITORY: "acme/bot",
    GITHUB_REPOSITORY_ID: "4242",
    GITHUB_EVENT_NAME: event,
    GITHUB_EVENT_PATH: write("event.json", JSON.stringify(body)),
    GITHUB_SHA: "merge-sha",
    GITHUB_RUN_ID: "9001",
    GITHUB_RUN_ATTEMPT: "2",
    ...extra,
  });

  test("a pull request uses its head commit, not the merge commit", () => {
    expect(getGitContext(env("pull_request", payload))).toEqual({
      repoOwner: "acme",
      repoName: "bot",
      repoId: 4242,
      refType: "PULL_REQUEST",
      prNumber: 17,
      headSha: "head-sha",
      headBranch: "feature",
      baseBranch: "main",
      defaultBranch: "main",
      workflowRunId: 9001,
      workflowRunAttempt: 2,
    });
  });

  test("a push reports its branch, and a schedule the default one", () => {
    expect(
      getGitContext(
        env(
          "push",
          { repository: payload.repository },
          { GITHUB_REF_NAME: "release" },
        ),
      ),
    ).toMatchObject({
      refType: "BRANCH",
      baseBranch: "release",
      defaultBranch: "main",
      headSha: "merge-sha",
    });
    expect(
      getGitContext(env("schedule", {}, { GITHUB_REF_NAME: "main" })),
    ).toMatchObject({ baseBranch: "main", defaultBranch: "main" });
  });

  test.each([
    ["push", payload, { GITHUB_REF_TYPE: "tag", GITHUB_REF_NAME: "v1" }],
    ["merge_group", payload, {}],
    ["pull_request", { repository: payload.repository }, {}],
    ["push", payload, { GITHUB_ACTIONS: undefined, GITHUB_REF_NAME: "main" }],
  ])(
    "%s without a branch or pull request is left out",
    (event, body, extra) => {
      expect(getGitContext(env(event, body, extra))).toBeUndefined();
    },
  );

  test("linking sends the context, never throws, and can be turned off", async () => {
    Object.assign(process.env, env("pull_request", payload));
    process.env.CONFIDENT_API_KEY = "key";
    const send = jest.spyOn(Api.prototype, "sendRequest");
    send.mockResolvedValueOnce({});
    await linkTestRunToRepository("run", 1);
    expect(send.mock.calls[0][2]).toMatchObject({
      testRunId: "run",
      exitCode: 1,
      git: { prNumber: 17 },
    });
    send.mockRejectedValueOnce(new Error("old server"));
    await linkTestRunToRepository("run", 0);
    expect(send).toHaveBeenCalledTimes(2);
    process.env.CONFIDENT_CI_LINK_OPT_OUT = "1";
    resetSettings();
    await linkTestRunToRepository("run", 0);
    expect(send).toHaveBeenCalledTimes(2);
  });
});

describe("the workflow", () => {
  const build = (extra = {}) =>
    buildWorkflow({
      defaultBranch: "main",
      project: detectNodeProject(directory, directory),
      testRunArgs: ["evals.test.ts"],
      secretSources: { CONFIDENT_API_KEY: "CONFIDENT_API_KEY" },
      env: {},
      workingDirectory: "",
      ...extra,
    });

  test.each([
    ["package-lock.json", "", "npm ci", "npx"],
    ["pnpm-lock.yaml", "", "pnpm install --frozen-lockfile", "pnpm exec"],
    ["yarn.lock", "# v1", "yarn install --frozen-lockfile", "yarn run"],
    ["yarn.lock", "__metadata:", "yarn install --immutable", "yarn run"],
    ["bun.lock", "", "bun install --frozen-lockfile", "bunx"],
    ["package.json", "{}", "npm install", "npx"],
  ])("%s (%s) is installed with `%s`", (file, content, install, run) => {
    write(file, content);
    const workflow = build();
    expect(workflow).toContain(`run: ${install}\n`);
    expect(workflow).toContain(`${run} deepeval test run evals.test.ts\n`);
  });

  test("a monorepo's lockfile and Node version are found in a parent", () => {
    write("pnpm-lock.yaml");
    write(".nvmrc", "v22.11.0\n");
    write("apps/bot/package.json", "{}");
    expect(
      detectNodeProject(path.join(directory, "apps/bot"), directory),
    ).toEqual({
      packageManager: "pnpm",
      hasLockfile: true,
      nodeVersion: "22.11.0",
    });
  });

  test("a Node too old for deepeval is raised", () => {
    write(".nvmrc", "18");
    expect(detectNodeProject(directory, directory).nodeVersion).toBe("22");
  });

  test("secrets, settings and the directory are written", () => {
    const workflow = build({
      secretSources: { OPENAI_API_KEY: "DEEPEVAL_OPENAI_API_KEY" },
      env: { CONFIDENT_REGION: "EU" },
      workingDirectory: "apps/bot",
    });
    expect(workflow).toContain(
      "      OPENAI_API_KEY: ${{ secrets.DEEPEVAL_OPENAI_API_KEY }}\n",
    );
    expect(workflow).toContain('      CONFIDENT_REGION: "EU"\n');
    expect(workflow).toContain('working-directory: "apps/bot"\n');
  });

  test("arguments are quoted for the shell", () => {
    expect(shellJoin(["a.ts", "-id", "it's $HOME"])).toBe(
      `a.ts -id 'it'"'"'s $HOME'`,
    );
  });
});

test.each([
  ["git@github.com:acme/bot.git", "github.com"],
  ["https://token@github.com/acme/bot", "github.com"],
  ["ssh://git@github.acme.com:22/acme/bot.git", "github.acme.com"],
])("%s is a GitHub remote", (url, host) => {
  expect(parseGitHubRemote(url)).toEqual({ host, owner: "acme", name: "bot" });
});

test("other remotes aren't", () => {
  expect(parseGitHubRemote("git@gitlab.com:acme/bot.git")).toBeUndefined();
  expect(parseGitHubRemote("https://github.com/acme")).toBeUndefined();
});

test("secret names", () => {
  expect(freeSecretName("X", new Set(["DEEPEVAL_X"]))).toBe("DEEPEVAL_X_2");
  const workflows = new Map([
    ["a.yml", "${{ secrets.OPENAI_API_KEY }}"],
    ["b.yml", "${{ secrets.OPENAI_API_KEY_2 }}"],
  ]);
  expect(workflowsUsingSecret(workflows, "OPENAI_API_KEY")).toEqual(["a.yml"]);
});

test("the last test run is remembered", () => {
  expect(loadInvocation()).toBeUndefined();
  saveInvocation({ paths: ["a.test.ts"], flags: ["-i"] });
  expect(loadInvocation()).toEqual({ paths: ["a.test.ts"], flags: ["-i"] });
});

describe("linkCi", () => {
  let remote: string;
  let work: string;
  let ghLog: string;
  const git = (cwd: string, ...args: string[]) =>
    // Jest's `process.env` is a copy that child processes don't inherit.
    execFileSync("git", args, {
      cwd,
      encoding: "utf-8",
      env: process.env,
    }).trim();

  /** A `gh` that's logged in to a repository with one secret already. */
  const installFakeGh = () => {
    ghLog = path.join(directory, "gh.log");
    const script = `#!/bin/sh
echo "$*" >> "${ghLog}"
case "$*" in
  *actions/secrets*) echo OPENAI_API_KEY ;;
  "api repos/acme/bot "*) echo 42 ;;
  "secret set"*) echo "stdin: $(cat)" >> "${ghLog}" ;;
  "pr create"*) echo "https://github.com/acme/bot/pull/7" ;;
esac
`;
    fs.writeFileSync(write("bin/gh"), script, { mode: 0o755 });
    fs.chmodSync(path.join(directory, "bin/gh"), 0o755);
    process.env.PATH = `${path.join(directory, "bin")}:${process.env.PATH}`;
  };

  beforeEach(() => {
    remote = path.join(directory, "remote.git");
    work = path.join(directory, "work");
    // GitHub's URL, served from a local repository.
    process.env.GIT_CONFIG_GLOBAL = write(
      "gitconfig",
      `[user]\nname = Test\nemail = test@example.com\n[init]\ndefaultBranch = main\n[url "${remote}"]\ninsteadOf = https://github.com/acme/bot.git\n`,
    );
    process.env.GIT_CONFIG_NOSYSTEM = "1";
    for (const name of Object.keys(process.env))
      if (name.endsWith("_API_KEY")) delete process.env[name];
    process.env.CONFIDENT_API_KEY = "confident-key";
    process.env.OPENAI_API_KEY = "openai-key";
    resetSettings();
    git(directory, "init", "--bare", remote);
    git(directory, "init", work);
    write(
      "work/package.json",
      JSON.stringify({ devDependencies: { deepeval: "1", vitest: "4" } }),
    );
    write("work/package-lock.json", "{}");
    git(work, "remote", "add", "origin", "https://github.com/acme/bot.git");
    git(work, "add", ".");
    git(work, "commit", "-m", "init");
    git(work, "push", "origin", "main");
    write("work/evals.test.ts", "// test");
    write("work/unrelated.txt", "mine");
    process.chdir(work);
    installFakeGh();
  });

  const run = (extra = {}) =>
    linkCi({
      path: "evals.test.ts",
      yes: true,
      branch: "deepeval/link-ci-cd",
      ...extra,
    });

  test("pushes the workflow and the tests, and leaves the checkout alone", async () => {
    const before = git(work, "status", "--porcelain");
    await run();
    const files = git(
      remote,
      "diff",
      "--name-only",
      "main",
      "deepeval/link-ci-cd",
    ).split("\n");
    expect(files).toEqual([".github/workflows/deepeval.yml", "evals.test.ts"]);
    expect(git(work, "status", "--porcelain")).toBe(before);
    expect(git(work, "worktree", "list").split("\n")).toHaveLength(1);

    // The existing secret isn't overwritten, and keys go in on stdin.
    const log = fs.readFileSync(ghLog, "utf-8");
    expect(log).toContain("secret set DEEPEVAL_OPENAI_API_KEY");
    expect(log).not.toContain("secret set OPENAI_API_KEY");
    expect(log).toContain("stdin: openai-key");
    expect(log).toContain("pr create");
    const workflow = git(
      remote,
      "show",
      "deepeval/link-ci-cd:.github/workflows/deepeval.yml",
    );
    expect(workflow).toContain(
      "OPENAI_API_KEY: ${{ secrets.DEEPEVAL_OPENAI_API_KEY }}",
    );
    expect(workflow).not.toContain("openai-key");
  });

  test("adds only the new files of a folder, and links as links", async () => {
    const secret = write("secret.txt", "private");
    write("work/tests/old.test.ts", "// old");
    git(work, "add", "tests");
    git(work, "commit", "-m", "tests");
    git(work, "push", "origin", "main");
    write("work/tests/nëw.test.ts", "// new");
    // Neither is about the tests, and one could hold keys.
    write("work/tests/notes.md", "mine");
    write("work/tests/.env.local", "KEY=1");
    fs.symlinkSync(secret, path.join(work, "tests/link.test.ts"));
    await run({ path: "tests" });

    const branch = "deepeval/link-ci-cd";
    const show = (...args: string[]) =>
      git(remote, "-c", "core.quotepath=false", ...args);
    expect(show("diff", "--name-only", "main", branch).split("\n")).toEqual([
      ".github/workflows/deepeval.yml",
      "tests/link.test.ts",
      "tests/nëw.test.ts",
    ]);
    // A link's content in git is the path it points to.
    expect(show("show", `${branch}:tests/link.test.ts`)).toBe(secret);
  });

  test("never adds a file with keys, even when it's named or linked to", async () => {
    write("work/.env.local", "KEY=1");
    fs.symlinkSync(".env.local", path.join(work, "keys.test.ts"));
    for (const file of [".env.local", "keys.test.ts"])
      await expect(run({ path: file })).rejects.toThrow("can hold your keys");
    expect(git(remote, "branch", "--list", "deepeval/*")).toBe("");
  });

  test("a new folder is added without files that hold keys", async () => {
    write("work/evals/a.test.ts", "// test");
    write("work/evals/helper.ts", "// helper");
    for (const name of [".npmrc", "tls.key", "service-account.json"])
      write(`work/evals/${name}`, "secret");
    await run({ path: "evals" });
    expect(
      git(remote, "diff", "--name-only", "main", "deepeval/link-ci-cd").split(
        "\n",
      ),
    ).toEqual([
      ".github/workflows/deepeval.yml",
      "evals/a.test.ts",
      "evals/helper.ts",
    ]);
  });

  test("an absolute path is written as CI has it", async () => {
    await run({ path: path.join(work, "evals.test.ts") });
    expect(
      git(remote, "show", "deepeval/link-ci-cd:.github/workflows/deepeval.yml"),
    ).toMatch(/deepeval test run evals\.test\.ts$/);
  });

  test("works in a clone of another branch only", async () => {
    git(work, "push", "origin", "main:refs/heads/dev");
    git(
      work,
      "config",
      "remote.origin.fetch",
      "+refs/heads/dev:refs/remotes/origin/dev",
    );
    git(work, "update-ref", "-d", "refs/remotes/origin/main");
    await run();
    expect(git(remote, "branch", "--list", "deepeval/*")).toContain("link-ci");
  });

  test("a branch name git won't take is refused before anything changes", async () => {
    await expect(run({ branch: "bad..name" })).rejects.toThrow("valid name");
    expect(
      fs.existsSync(ghLog) ? fs.readFileSync(ghLog, "utf-8") : "",
    ).not.toContain("secret set");
  });

  test("a test that's a link is added with what it points to", async () => {
    fs.symlinkSync("evals.test.ts", path.join(work, "link.test.ts"));
    await run({ path: "link.test.ts" });
    const branch = "deepeval/link-ci-cd";
    expect(
      git(remote, "diff", "--name-only", "main", branch).split("\n"),
    ).toEqual([
      ".github/workflows/deepeval.yml",
      "evals.test.ts",
      "link.test.ts",
    ]);
    expect(git(remote, "show", `${branch}:link.test.ts`)).toBe("evals.test.ts");
  });

  test("does nothing when a workflow already runs the tests", async () => {
    write("work/.github/workflows/ci.yml", "run: npx deepeval test run evals");
    git(work, "add", ".github");
    git(work, "commit", "-m", "ci");
    git(work, "push", "origin", "main");
    await run();
    expect(git(remote, "branch", "--list", "deepeval/*")).toBe("");
  });

  test("refuses a branch that exists, before setting any secret", async () => {
    git(work, "push", "origin", "main:refs/heads/deepeval/link-ci-cd");
    await expect(run()).rejects.toThrow("--branch deepeval/link-ci-cd-2");
    expect(fs.readFileSync(ghLog, "utf-8")).not.toContain("secret set");
  });

  describe("with a dataset", () => {
    let send: jest.SpyInstance;
    const gate = (extra = {}) =>
      linkEvalGate({
        dataset: "support",
        evaluatorCollection: "Quality",
        yes: true,
        branch: "deepeval/link-ci-cd",
        ...extra,
      });
    const pushed = (file: string) =>
      git(remote, "show", `deepeval/link-ci-cd:${file}`);

    beforeEach(() => {
      send = jest
        .spyOn(Api.prototype, "sendRequest")
        .mockResolvedValue({ data: null, link: "https://app/ci-cd" });
    });

    test("pushes the check and a run() to fill in, and connects the repository", async () => {
      await gate();
      const workflow = pushed(".github/workflows/confident-eval-gate.yml");
      expect(workflow).toContain("actions/eval-gate@v1");
      expect(workflow).toContain("actions/setup-node@v4");
      expect(workflow).toContain("run: npm ci");
      expect(workflow).toContain(
        "confident_api_key: ${{ secrets.CONFIDENT_API_KEY }}",
      );
      expect(workflow).toContain(
        "OPENAI_API_KEY: ${{ secrets.DEEPEVAL_OPENAI_API_KEY }}",
      );
      expect(pushed("confident_eval.ts")).toContain(
        "export async function run(input: string)",
      );
      const bodies = send.mock.calls.map(([, , body]) => body);
      expect(bodies[1]).toMatchObject({
        repoId: 42,
        owner: "acme",
        datasetAlias: "support",
        evaluatorCollection: "Quality",
      });
      expect(bodies[2]).toMatchObject({ linkPullRequestNumber: 7 });
    });

    test("adds the run() that's here already", async () => {
      write("work/confident_eval.js", "export const run = String;");
      await gate();
      expect(pushed("confident_eval.js")).toBe("export const run = String;");
      expect(() => pushed("confident_eval.ts")).toThrow();
    });

    describe("that's multi-turn", () => {
      const printed = () =>
        (console.log as jest.Mock).mock.calls.flat().join("\n");
      beforeEach(() =>
        send.mockResolvedValue({
          data: { multiTurn: true },
          link: "https://app/ci-cd",
        }),
      );

      test("pushes a run() that follows the conversation", async () => {
        await gate();
        expect(pushed("confident_eval.ts")).toContain(
          "{ turns, threadId }: Conversation",
        );
        const calls = fs.readFileSync(ghLog, "utf-8");
        expect(calls).toContain("run(input, { turns, threadId })");
        expect(calls).not.toContain("run(input)");
        expect(printed()).toContain(
          "Implement run(input, { turns, threadId })",
        );
      });

      test("points out the signature to a run() that's here already", async () => {
        write("work/confident_eval.js", "export const run = String;");
        await gate();
        expect(pushed("confident_eval.js")).toBe("export const run = String;");
        expect(printed()).toContain(
          "confident_eval.js needs run(input, { turns, threadId })",
        );
      });

      test("points it out when the check is on the default branch", async () => {
        write("work/.github/workflows/confident-eval-gate.yml", "name: x");
        write("work/confident_eval.py", "def run(input): ...");
        git(work, "add", ".github", "confident_eval.py");
        git(work, "commit", "-m", "gate");
        git(work, "push", "origin", "main");
        await gate();
        expect(printed()).toContain(
          "confident_eval.py needs run(input, turns, thread_id)",
        );
      });
    });

    test("pushes nothing when the dataset needs other evaluators", async () => {
      send
        .mockResolvedValueOnce({ data: null })
        .mockRejectedValueOnce(new Error("pass a multi-turn collection"));
      await expect(gate()).rejects.toThrow("pass a multi-turn collection");
      expect(git(remote, "branch", "--list")).toBe("* main");
      expect(fs.readFileSync(ghLog, "utf-8")).not.toContain("secret set");
    });

    test("only connects a repository that has the check", async () => {
      write("work/.github/workflows/confident-eval-gate.yml", "name: x");
      git(work, "add", ".github");
      git(work, "commit", "-m", "gate");
      git(work, "push", "origin", "main");
      await gate();
      expect(send).toHaveBeenCalledTimes(1);
      expect(git(remote, "branch", "--list")).toBe("* main");
    });

    test("changes nothing for one connected through the GitHub App", async () => {
      send.mockResolvedValue({ data: { source: "INTEGRATION" } });
      await expect(gate()).rejects.toThrow("GitHub App");
      expect(send).toHaveBeenCalledTimes(1);
      expect(fs.readFileSync(ghLog, "utf-8")).not.toContain("secret set");
    });

    test("needs a dataset for its version, and an API CI can reach", async () => {
      await expect(
        gate({ dataset: undefined, datasetVersion: "1" }),
      ).rejects.toThrow("--dataset too");
      process.env.CONFIDENT_BASE_URL = "http://localhost:3000";
      resetSettings();
      await expect(gate()).rejects.toThrow("can't reach");
    });
  });

  test("needs a test run or a path that exists", async () => {
    await expect(run({ path: undefined })).rejects.toThrow("No test run found");
    await expect(run({ path: "nope.test.ts" })).rejects.toThrow(
      "doesn't exist",
    );
  });
});
