// Which of the user's local API keys go to the repository's secrets, and under
// which names. A secret the repository already has is never replaced unasked.

import { promptCheckbox, promptSelect, promptText } from "@/cli/auth/flow";
import { CONFIDENT_API_KEY_SECRET } from "@/cli/link-ci/constants";
import { fullName, runGh, type GitHubRepository } from "@/cli/link-ci/git";
import { settingsSchema } from "@/config/schema";
import { getSettings } from "@/config/settings";

export interface SecretPlan {
  /** Environment variable to the secret the workflow reads it from. */
  sources: Record<string, string>;
  /** Secrets to set, by name. */
  values: Record<string, string>;
  /** Secrets the user still has to add. */
  missing: string[];
}

export function localApiKeys(): Record<string, string> {
  const settings = getSettings() as Record<string, unknown>;
  const keys: Record<string, string> = {};
  for (const name of Object.keys(settingsSchema.shape)) {
    const value = settings[name];
    if (name.endsWith("_API_KEY") && typeof value === "string" && value)
      keys[name] = value;
  }
  return keys;
}

export function joinNames(names: string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** Ask which local keys CI needs, when there are several to choose from. */
export async function chooseKeys(
  names: string[],
  localKeys: Record<string, string>,
  yes: boolean,
): Promise<string[]> {
  const optional = names.filter(
    (name) => name !== CONFIDENT_API_KEY_SECRET && name in localKeys,
  );
  if (yes || optional.length <= 1) return names;
  const chosen = await promptCheckbox(
    `Which of your local keys does CI need? The workflow gets ${CONFIDENT_API_KEY_SECRET} and the ones you pick.`,
    optional.map((name): [string, string] => [name, name]),
    0,
  );
  return names.filter(
    (name) => !optional.includes(name) || chosen.includes(name),
  );
}

interface ExistingSecrets {
  repository: Set<string>;
  organization: Set<string>;
}

function listSecrets(
  repository: GitHubRepository,
  scope: "secrets" | "organization-secrets",
): Set<string> | undefined {
  const { ok, stdout } = runGh([
    "api",
    `repos/${fullName(repository)}/actions/${scope}`,
    "--paginate",
    "--jq",
    ".secrets[].name",
    ...(repository.host === "github.com"
      ? []
      : ["--hostname", repository.host]),
  ]);
  if (!ok) return undefined;
  return new Set(
    stdout
      .split("\n")
      .map((line) => line.trim().toUpperCase())
      .filter(Boolean),
  );
}

export function workflowsUsingSecret(
  workflows: Map<string, string>,
  name: string,
): string[] {
  const pattern = new RegExp(
    `secrets\\s*(?:\\.\\s*${name}\\b|\\[\\s*['"]${name}['"]\\s*\\])`,
    "i",
  );
  return [...workflows]
    .filter(([, content]) => pattern.test(content))
    .map(([path]) => path);
}

export function freeSecretName(name: string, taken: Set<string>): string {
  const base = `DEEPEVAL_${name}`;
  let candidate = base;
  for (let suffix = 2; taken.has(candidate); suffix++)
    candidate = `${base}_${suffix}`;
  return candidate;
}

function secretNameProblem(
  name: string,
  taken: Set<string>,
): string | undefined {
  if (!/^[A-Z_][A-Z0-9_]*$/.test(name))
    return "Secret names can only contain letters, numbers and underscores, and can't start with a number.";
  if (name.startsWith("GITHUB_"))
    return "Secret names can't start with GITHUB_.";
  if (taken.has(name)) return `${name} is already in use. Choose another name.`;
  return undefined;
}

async function askSecretName(
  name: string,
  taken: Set<string>,
): Promise<string> {
  for (;;) {
    const answer = await promptText(
      `Name of the new secret for your ${name}`,
      freeSecretName(name, taken),
    );
    const candidate = answer.trim().toUpperCase();
    const problem = secretNameProblem(candidate, taken);
    if (!problem) return candidate;
    console.log(`⚠ ${problem}`);
  }
}

/**
 * Decide what to do with each secret. Only reads from GitHub, so cancelling a
 * prompt here changes nothing.
 */
export async function planSecrets(
  repository: GitHubRepository,
  names: string[],
  localKeys: Record<string, string>,
  options: {
    useGh: boolean;
    yes: boolean;
    workflows: Map<string, string>;
    confirm: (message: string) => Promise<boolean>;
  },
): Promise<SecretPlan> {
  const { yes, workflows } = options;
  const plan: SecretPlan = {
    sources: Object.fromEntries(names.map((name) => [name, name])),
    values: {},
    missing: names,
  };
  if (!options.useGh) return plan;

  const inRepository = listSecrets(repository, "secrets");
  if (!inRepository) {
    console.log(
      `⚠ Couldn't check which secrets ${fullName(repository)} already has, so link-ci leaves them alone.`,
    );
    return plan;
  }
  const existing: ExistingSecrets = {
    repository: inRepository,
    // Listing these needs more access than most people have.
    organization: listSecrets(repository, "organization-secrets") ?? new Set(),
  };
  const taken = new Set([
    ...existing.repository,
    ...existing.organization,
    ...names,
  ]);
  const exists = (name: string) =>
    existing.repository.has(name) || existing.organization.has(name);
  plan.missing = names.filter((name) => !exists(name));

  const local = names.filter((name) => name in localKeys);
  if (
    !local.length ||
    !(await options.confirm(
      `Copy your local ${joinNames(local)} to the repository secrets of ${fullName(repository)} with gh?`,
    ))
  )
    return plan;
  plan.missing = plan.missing.filter((name) => !local.includes(name));

  for (const name of local) {
    if (!exists(name)) {
      plan.values[name] = localKeys[name];
      continue;
    }
    const isRepositorySecret = existing.repository.has(name);
    const usedBy = workflowsUsingSecret(workflows, name);
    const description =
      `${name} is already ` +
      (isRepositorySecret
        ? `a secret of ${fullName(repository)}`
        : `an organization secret available to ${fullName(repository)}`) +
      (usedBy.length ? `, used by ${joinNames(usedBy)}` : "") +
      ".";
    const choice = yes
      ? "rename"
      : await promptSelect(
          `${description} What should link-ci do with your local ${name}?`,
          [
            ["Save yours under a new name", "rename"],
            [
              "Keep the existing secret" +
                (name === CONFIDENT_API_KEY_SECRET
                  ? " (only if it's this project's API key)"
                  : ""),
              "keep",
            ],
            [
              isRepositorySecret
                ? "Overwrite it"
                : "Add yours as a repository secret, which overrides it here",
              "overwrite",
            ],
          ],
        );
    if (choice === "keep") continue;
    if (choice === "overwrite") {
      plan.values[name] = localKeys[name];
      continue;
    }
    const renamed = yes
      ? freeSecretName(name, taken)
      : await askSecretName(name, taken);
    taken.add(renamed);
    plan.sources[name] = renamed;
    plan.values[renamed] = localKeys[name];
    if (yes)
      console.log(
        `⚠ ${description} Your local ${name} goes in a new secret, ${renamed}, and the workflow reads it from there.`,
      );
  }
  return plan;
}

/** Returns the secrets that couldn't be set. */
export function setSecrets(
  repository: GitHubRepository,
  values: Record<string, string>,
): string[] {
  return Object.entries(values)
    .filter(
      ([name, value]) =>
        // On stdin, as arguments are visible to other processes.
        !runGh(
          [
            "secret",
            "set",
            name,
            "--repo",
            `${repository.host}/${fullName(repository)}`,
          ],
          value,
        ).ok,
    )
    .map(([name]) => name);
}
