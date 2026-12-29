import { z } from "zod";

/**
 * `yes` / `no` / `borderline` verdict, as the bundled prompts ask for.
 * Mirrors `YesNoBorderline` in deepeval/metrics/base_metric.py, including its
 * legacy alias: an older `idk` reply is read as `borderline`.
 */
export const YesNoBorderlineSchema = z.preprocess(
  (value) =>
    typeof value === "string" && value.trim().toLowerCase() === "idk"
      ? "borderline"
      : value,
  z.enum(["yes", "no", "borderline"]),
);
