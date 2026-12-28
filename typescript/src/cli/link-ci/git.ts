// The git and GitHub CLI calls `deepeval link-ci` makes, with the user's own
// credentials. Nothing here sends a GitHub token anywhere.

import { spawnSync } from "child_process";
import * as fs from "fs";

export class LinkCiError extends Error {}

export interface GitHubRepository {
  host: string;
  owner: string;
  name: string;
}

export const fullName = ({ owner, name }: GitHubRepository) =>
  `${owner}/${name}`;
export const repositoryUrl = (repository: GitHubRepository) =>
  `https://${repository.host}/${fullName(repository)}`;

export function parseGitHubRemote(url: string): GitHubRepository | undefined {
  const match =
    /^git@([^:]+):(.+)$/.exec(url.trim()) ??
    /^(?:https?|ssh|git):\/\/(?:[^@/]+@)?([^/:]+)(?::\d+)?\/(.+)$/.exec(
      url.trim(),
    );
  if (!match) return undefined;
  const host = match[1].toLowerCase();
  const parts = match[2]
    .replace(/\/+$/, "")
    .replace(/\.git$/, "")
    .split("/");
  if (!host.includes("github") || parts.length !== 2 || !parts.every(Boolean))
    return undefined;
  return { host, owner: parts[0], name: parts[1] };
}

// ==========================================
// git
// ==========================================

export function runGit(args: string[], cwd: string): string {
  const result = spawnSync("git", args, {
    cwd,
    encoding: "utf-8",
    env: process.env,
    // The default of 1 MiB is less than a large repository's list of files.
    maxBuffer: Infinity,
  });
  if (result.error)
    throw new LinkCiError(
      (result.error as NodeJS.ErrnoException).code === "ENOENT"
        ? "git isn't installed or isn't on your PATH."
        : `\`git ${args.join(" ")}\` failed: ${result.error.message}`,
    );
  if (result.status !== 0) {
    const detail = (result.stderr || result.stdout).trim();
    throw new LinkCiError(`\`git ${args.join(" ")}\` failed: ${detail}`);
  }
  return result.stdout.trim();
}

function tryGit(args: string[], cwd: string): string | undefined {
  try {
    return runGit(args, cwd);
  } catch {
    return undefined;
  }
}

export function findRepositoryRoot(cwd: string): string | undefined {
  const root = tryGit(["rev-parse", "--show-toplevel"], cwd);
  return root ? fs.realpathSync(root) : undefined;
}

export function findGitHubRepository(
  root: string,
): GitHubRepository | undefined {
  // The configured URL, not `git remote get-url`, which expands `insteadOf`.
  const url = tryGit(["config", "--get", "remote.origin.url"], root);
  return url ? parseGitHubRemote(url) : undefined;
}

/**
 * Asked of the remote itself. The clone's `origin/HEAD` is only the fallback:
 * it's set once, so it goes stale when the default branch changes on GitHub.
 */
export function findDefaultBranch(root: string): string {
  const listed = tryGit(["ls-remote", "--symref", "origin", "HEAD"], root);
  const remote = /^ref: refs\/heads\/(.+)\tHEAD$/m.exec(listed ?? "")?.[1];
  if (remote) return remote;
  const local = tryGit(
    ["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
    root,
  );
  if (local?.startsWith("origin/")) return local.slice("origin/".length);
  throw new LinkCiError(
    "Couldn't find the default branch of the origin remote.",
  );
}

export function readOnRef(
  root: string,
  ref: string,
  path: string,
): string | undefined {
  return tryGit(["show", `${ref}:${path}`], root);
}

export function existsOnRef(root: string, ref: string, path: string): boolean {
  return tryGit(["cat-file", "-e", `${ref}:${path}`], root) !== undefined;
}

/** Every file under `path`, or in the whole repository when it's empty. */
export function listFilesOnRef(
  root: string,
  ref: string,
  path: string,
): Set<string> {
  return new Set(
    splitNames(
      runGit(
        ["ls-tree", "-r", "-z", "--name-only", ref, ...(path ? [path] : [])],
        root,
      ),
    ),
  );
}

/** Files under `path` that git tracks, or would if they were added. */
export function listLocalFiles(root: string, path: string): string[] {
  const listed = runGit(
    [
      "ls-files",
      "-z",
      "--cached",
      "--others",
      "--exclude-standard",
      "--",
      path || ".",
    ],
    root,
  );
  return splitNames(listed);
}

// Without `-z`, git quotes names that aren't plain ASCII.
const splitNames = (output: string) => output.split("\0").filter(Boolean);

export function readWorkflowsOnRef(
  root: string,
  ref: string,
): Map<string, string> {
  const names =
    tryGit(["ls-tree", "--name-only", `${ref}:.github/workflows`], root) ?? "";
  const workflows = new Map<string, string>();
  for (const name of names.split("\n")) {
    if (!/\.ya?ml$/.test(name)) continue;
    const path = `.github/workflows/${name}`;
    const content = readOnRef(root, ref, path);
    if (content !== undefined) workflows.set(path, content);
  }
  return workflows;
}

export function listRemoteBranches(root: string): Set<string> {
  const heads = runGit(["ls-remote", "--heads", "origin"], root);
  return new Set(
    [...heads.matchAll(/\trefs\/heads\/(.+)$/gm)].map((match) => match[1]),
  );
}

// ==========================================
// GitHub CLI
// ==========================================

export interface GhResult {
  ok: boolean;
  stdout: string;
}

export function runGh(args: string[], input?: string): GhResult {
  const result = spawnSync("gh", args, {
    encoding: "utf-8",
    input,
    env: process.env,
  });
  return {
    ok: !result.error && result.status === 0,
    stdout: result.stdout ?? "",
  };
}

export const isGhInstalled = () => runGh(["--version"]).ok;

export const isGhLoggedIn = (host: string) =>
  runGh(["auth", "status", "--hostname", host]).ok;

export function loginGh(host: string): void {
  spawnSync("gh", ["auth", "login", "--hostname", host], {
    stdio: "inherit",
    env: process.env,
  });
}

/** The variable `gh` signs in to `host` with, ahead of its own login. */
export function findGhTokenVariable(host: string): string | undefined {
  const names =
    host === "github.com" || host.endsWith(".ghe.com")
      ? ["GH_TOKEN", "GITHUB_TOKEN"]
      : ["GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"];
  return names.find((name) => process.env[name]);
}
