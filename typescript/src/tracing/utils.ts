import { parseBool } from "@/config/utils";

export enum Environment {
  PRODUCTION = "production",
  DEVELOPMENT = "development",
  STAGING = "staging",
  TESTING = "testing",
}

export function tracingEnabled() {
  return parseBool(process.env.CONFIDENT_TRACING_ENABLED) ?? true;
}

/** Whether to trace DeepEval's own metric and model methods. */
export function isTraceInternalEnabled(): boolean {
  return parseBool(process.env.CONFIDENT_TRACE_INTERNAL) ?? false;
}

export function validateEnvironment(environment: Environment): void {
  const validEnvironments = Object.values(Environment);
  if (!validEnvironments.includes(environment as Environment)) {
    const validValues = validEnvironments.map((env) => `"${env}"`).join(", ");
    throw new Error(
      `Invalid environment: ${environment}. Please use one of the following instead: ${validValues}`,
    );
  }
}

export function validateSamplingRate(samplingRate: number): void {
  if (!Number.isFinite(samplingRate) || samplingRate < 0 || samplingRate > 1) {
    throw new Error(
      `Invalid sampling rate: ${samplingRate}. Please use a value between 0 and 1`,
    );
  }
}

export function toZodCompatibleISO(
  date: Date,
  microsecondPrecision = false,
): string {
  const iso = date.toISOString();

  if (microsecondPrecision) {
    const [base, rest] = iso.split(".");
    const [ms, _z] = rest.split("Z");
    return `${base}.${ms.padEnd(6, "0")}Z`;
  }

  return iso;
}

export function toZodCompatibleIso(dt: Date): string {
  return dt.toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function prepareToolCallInputParameters(
  input: any,
): Record<string, any> {
  let res = input;
  if (typeof res === "string") {
    try {
      res = JSON.parse(res);
    } catch {
      // leave as string; wrapped below
    }
  }
  if (res === null || res === undefined || typeof res !== "object") {
    return { output: res };
  }
  if (Array.isArray(res)) {
    return { output: res };
  }
  return res;
}
