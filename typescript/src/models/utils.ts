import { z, type ZodType } from "zod";
import { DeepEvalError } from "@/errors";

/** What a model call used, alongside its output. */
export interface ModelUsage {
  /** In USD. `null` when the model's prices aren't known. */
  cost: number | null;
  /** Unset when the provider doesn't report it. */
  inputTokens?: number;
  outputTokens?: number;
}

export function computeCost(
  inputTokens: number | null | undefined,
  outputTokens: number | null | undefined,
  costPerInputToken?: number,
  costPerOutputToken?: number,
): number | null {
  if (costPerInputToken == null || costPerOutputToken == null) {
    return null;
  }
  return (
    (inputTokens ?? 0) * costPerInputToken +
    (outputTokens ?? 0) * costPerOutputToken
  );
}

export function extractJson(text: string): unknown {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end === -1 || end < start) {
    throw new Error(
      "The evaluation model did not return valid JSON. Please use a more capable evaluation model.",
    );
  }
  const candidate = text.slice(start, end + 1);
  try {
    return JSON.parse(candidate);
  } catch {
    // Some models emit a trailing comma before a closing ] or }. Strip it and
    // retry, but only after a direct parse fails, so valid JSON string values
    // containing ", ]" or ", }" are never corrupted.
    return JSON.parse(candidate.replace(/,\s*([}\]])/g, "$1"));
  }
}

/**
 * `output` as `schema` describes it.
 *
 * Every shipped provider parses against the schema itself, so this is a no-op
 * for them. A custom model that ignores the `schema` argument hands back raw
 * text instead, which callers would otherwise destructure into `undefined` and
 * fail on far from the cause.
 */
export function parseModelOutput<T>(
  output: unknown,
  schema: ZodType<T>,
  errorMessage: () => string,
): T {
  const parsed = schema.safeParse(output);
  if (parsed.success) return parsed.data;
  if (typeof output === "string") {
    try {
      return schema.parse(extractJson(output));
    } catch {
      // Fall through to the error below, which names the real problem.
    }
  }
  throw new DeepEvalError(errorMessage());
}

export function toJsonSchema(schema: ZodType): Record<string, unknown> {
  return z.toJSONSchema(schema, {
    unrepresentable: "any",
  }) as Record<string, unknown>;
}

export function requireApiKey(
  key: string | undefined,
  provider: string,
  envVar: string,
): string {
  if (!key) {
    throw new Error(
      `${provider} API key is not configured. Set ${envVar} in your environment or pass \`apiKey\`.`,
    );
  }
  return key;
}

export async function importOptional(
  pkg: string,
  provider: string,
): Promise<any> {
  try {
    return await import(pkg);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    if (code === "MODULE_NOT_FOUND" || code === "ERR_MODULE_NOT_FOUND") {
      // `pkg` can be a path inside a package.
      const name = pkg
        .split("/")
        .slice(0, pkg.startsWith("@") ? 2 : 1)
        .join("/");
      throw new Error(
        `The '${name}' package is required to use ${provider} with deepeval. Install it with: npm install ${name}`,
      );
    }
    throw err;
  }
}
