import { z } from "zod";

// Mirrors bencheval/metrics/turn_contextual_relevancy/schema.py.

export const ContextualRelevancyVerdictSchema = z.object({
  statement: z.string(),
  verdict: z.string(),
  reason: z.string().nullish(),
});

export const ContextualRelevancyVerdictsSchema = z.object({
  verdicts: z.array(ContextualRelevancyVerdictSchema),
});

export const ContextualRelevancyScoreReasonSchema = z.object({
  reason: z.string(),
});

export type ContextualRelevancyVerdict = z.infer<
  typeof ContextualRelevancyVerdictSchema
>;

export interface InteractionContextualRelevancyScore {
  score: number;
  reason?: string;
  verdicts: ContextualRelevancyVerdict[];
}
