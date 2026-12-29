import { Command } from "commander";
import { linkCi } from "@/cli/link-ci/command";
import { linkEvalGate } from "@/cli/link-ci/eval-gate";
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
    .option(
      "--dataset <alias>",
      "Add Confident AI's eval gate instead of `deepeval test run`: every pull request runs `run(input)` in confident_eval.ts on this dataset's goldens, or simulates a conversation with it for each golden of a multi-turn dataset. Needs the GitHub CLI.",
    )
    .option(
      "--dataset-version <version>",
      "The version of --dataset to gate on. Defaults to the latest.",
    )
    .option(
      "--evaluator-collection <name>",
      "The evaluator collection Confident AI scores each pull request with. Implies the eval gate, like --dataset. Pass a new one when switching the repository between single-turn and multi-turn datasets.",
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
        const { yes = false, branch } = options;
        const gate = {
          "--dataset": options.dataset,
          "--dataset-version": options.datasetVersion,
          "--evaluator-collection": options.evaluatorCollection,
        };
        // Such as from an unset variable, which mustn't set up something else.
        for (const [flag, value] of Object.entries(gate))
          if (value !== undefined && !value.trim())
            throw new LinkCiError(`${flag} can't be empty.`);
        const isEvalGate = Object.values(gate).some(Boolean);
        if (!isEvalGate) {
          await linkCi({ path, yes, branch });
          return;
        }
        if (path)
          throw new LinkCiError(
            "Pass either the tests to run or --dataset/--evaluator-collection, not both.",
          );
        await linkEvalGate({
          dataset: options.dataset,
          datasetVersion: options.datasetVersion,
          evaluatorCollection: options.evaluatorCollection,
          yes,
          branch,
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
