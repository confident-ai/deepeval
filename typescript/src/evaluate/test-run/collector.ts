import {
  logHyperparameters,
  type Hyperparameters,
} from "@/evaluate/hyperparameters";
import { EvaluatedCase } from "@/evaluate/types";
import { getIsRunningDeepEval } from "@/utils";
import { getResultsDir, persistCase } from "@/evaluate/test-run/store";

class ResultCollector {
  private cases: EvaluatedCase[] = [];

  record(evaluatedCase: EvaluatedCase): void {
    if (getIsRunningDeepEval()) {
      this.cases.push(evaluatedCase);
      persistCase(evaluatedCase);
    }
  }

  add(evaluatedCase: EvaluatedCase): void {
    this.cases.push(evaluatedCase);
  }

  getCases(): EvaluatedCase[] {
    return [...this.cases];
  }

  get size(): number {
    return this.cases.length;
  }

  reset(): void {
    this.cases = [];
  }
}

export const globalResultCollector = new ResultCollector();

/**
 * Under `deepeval test run`, the command posts one run with everything in it.
 * Hands `cases` to it and returns true, or returns false outside of one.
 */
export function joinCommandLineRun(
  cases: EvaluatedCase[],
  hyperparameters?: Hyperparameters,
): boolean {
  if (!getIsRunningDeepEval() || !getResultsDir()) return false;
  cases.forEach((each) => globalResultCollector.record(each));
  if (hyperparameters) logHyperparameters(hyperparameters);
  return true;
}
