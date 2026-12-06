import { z } from "zod";

// Mirrors bencheval/metrics/json_correctness/schema.py.

export const JsonCorrectnessScoreReasonSchema = z.object({
  reason: z.string(),
});
