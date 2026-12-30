import { ZodError, type ZodType } from "zod";
import type { BaseClassifier } from "@/classifiers/base-classifier";
import { DeepEvalError } from "@/errors";
import { generateWithSchema } from "@/metrics/utils";
import type { DeepEvalBaseLLM } from "@/models";

export const MAX_ATTEMPTS = 2;

/** The judge answered, but not with what it was asked for. */
export const isUnreadable = (error: unknown): boolean =>
  error instanceof DeepEvalError ||
  error instanceof ZodError ||
  error instanceof SyntaxError ||
  (error instanceof Error && error.message.includes("valid JSON"));

/** A bug in the code that was called, such as a custom model's. */
export const isProgrammingError = (error: unknown): boolean =>
  error instanceof ReferenceError ||
  // `fetch` throws one with the reason as its cause when it can't connect.
  (error instanceof TypeError && error.cause === undefined);

/** Ask the judge, and once more if its answer can't be read. */
export async function generate<T>(
  classifier: BaseClassifier,
  prompt: string,
  schema: ZodType<T>,
  model: DeepEvalBaseLLM | undefined = classifier.model,
  attempts = MAX_ATTEMPTS,
): Promise<T> {
  const judge = {
    name: classifier.name,
    model,
    accrueUsage: classifier.accrueUsage.bind(classifier),
  };
  for (let attempt = 1; ; attempt++) {
    try {
      return await generateWithSchema(judge, prompt, schema);
    } catch (error) {
      if (attempt >= attempts || !isUnreadable(error)) throw error;
    }
  }
}

/** Returns how many seconds it has been. */
export function stopwatch(): () => number {
  const started = performance.now();
  return () => (performance.now() - started) / 1000;
}
