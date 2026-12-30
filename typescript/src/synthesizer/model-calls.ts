import { z, type ZodType } from "zod";
import { DeepEvalError } from "@/errors";
import type { DeepEvalBaseLLM } from "@/models";
import { parseModelOutput } from "@/models/utils";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";

/** A score. Models can put it in quotes. */
export const scoreSchema = z.preprocess(
  (score) =>
    typeof score === "string" && score.trim() !== "" ? Number(score) : score,
  z.number(),
);

/** Every call to a model in one generation: how many at once, and their cost. */
export class ModelCalls {
  /** In USD. `undefined` when a model's prices aren't known. */
  cost?: number = 0;

  private running = 0;
  private readonly waiting: (() => void)[] = [];
  private failure?: { error: unknown };

  constructor(private readonly maxConcurrent: number) {}

  /** Make no more calls, as the generation they're for has failed. */
  abandon(error: unknown): void {
    this.failure ??= { error };
  }

  async ask<T>(
    model: DeepEvalBaseLLM,
    prompt: string,
    schema: ZodType<T>,
  ): Promise<T> {
    const output = await this.call(model, () => model.generate(prompt, schema));
    return parseModelOutput(
      output,
      schema,
      () =>
        `The synthesizer's model '${model.getModelName()}' didn't return the JSON it was asked for. Please use a more capable model.`,
    );
  }

  async write(model: DeepEvalBaseLLM, prompt: string): Promise<string> {
    const output: unknown = await this.call(model, () =>
      model.generate(prompt),
    );
    if (typeof output === "string") return output;
    throw new DeepEvalError(
      `The synthesizer's model '${model.getModelName()}' didn't return text as \`output\`.`,
    );
  }

  private async call<T>(
    model: DeepEvalBaseLLM,
    generate: () => ReturnType<typeof model.generate<T>>,
  ): Promise<T> {
    if (this.running >= this.maxConcurrent)
      await new Promise<void>((resolve) => this.waiting.push(resolve));
    else this.running++;
    try {
      if (this.failure) throw this.failure.error;
      const { output, cost } = await withoutAutomaticTracing(generate);
      this.cost =
        cost == null || this.cost === undefined ? undefined : this.cost + cost;
      return output;
    } finally {
      // Hand this place on, or give it up.
      const next = this.waiting.shift();
      if (next) next();
      else this.running--;
    }
  }
}
