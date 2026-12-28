import { Command } from "commander";
import { linkCi } from "@/cli/link-ci/command";
import { DEFAULT_BRANCH_NAME } from "@/cli/link-ci/constants";
import { LinkCiError } from "@/cli/link-ci/git";
import { PromptCancelledError } from "@/cli/utils";

export function registerLinkCiCommand(program: Command): void {
  program
    .command("link-ci")
    .description(
      "Open a pull request that runs your last `deepeval test run` with GitHub Actions on every pull request. " +
        "Uses your own git and GitHub CLI login; no GitHub token is sent to Confident AI.",
    )
    .argument(
      "[path]",
      "The tests to run in CI. Defaults to those of your last `deepeval test run` in this directory, with the same options.",
    )
    .option("--dataset <alias>", "Not supported for TypeScript projects yet.")
    .option(
      "--dataset-version <version>",
      "Not supported for TypeScript projects yet.",
    )
    .option(
      "--evaluator-collection <name>",
      "Not supported for TypeScript projects yet.",
    )
    .option(
      "-y, --yes",
      "Answer yes to every prompt: include uncommitted test files, and copy every local API key to the repository's secrets. " +
        "A secret the repository already has is saved under a new name, not overwritten.",
    )
    .option(
      "--branch <branch>",
      "The branch to open the pull request from.",
      DEFAULT_BRANCH_NAME,
    )
    .action(async (path: string | undefined, options) => {
      try {
        if (
          options.dataset ||
          options.datasetVersion ||
          options.evaluatorCollection
        )
          throw new LinkCiError(
            "Checking pull requests on a dataset isn't supported for TypeScript projects yet: the check can only run a Python app. " +
              "To run your tests on every pull request instead, use `npx deepeval link-ci <path>`.",
          );
        await linkCi({
          path,
          yes: options.yes ?? false,
          branch: options.branch,
        });
      } catch (error) {
        if (error instanceof PromptCancelledError)
          console.log("\nCancelled. Nothing was pushed.");
        else if (error instanceof LinkCiError)
          console.error(`❌ ${error.message}`);
        else throw error;
        process.exitCode = 1;
      }
    });
}
