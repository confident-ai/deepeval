// Central error types, mirroring bencheval/errors.py.

export class BenchEvalError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BenchEvalError";
  }
}

/**
 * Raised when a metric is run on a test case that is missing required params.
 * The evaluate() runner can treat this specially (skip) vs. a hard error.
 */
export class MissingTestCaseParamsError extends BenchEvalError {
  constructor(message: string) {
    super(message);
    this.name = "MissingTestCaseParamsError";
  }
}
