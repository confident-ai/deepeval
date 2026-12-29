import { z } from "zod";
import { YesNoBorderlineSchema } from "@/metrics/verdict";

// Mirrors deepeval/metrics/faithfulness/schema.py.

export const TruthsSchema = z.object({ truths: z.array(z.string()) });
export const ClaimsSchema = z.object({ claims: z.array(z.string()) });

export const FaithfulnessVerdictSchema = z.object({
  verdict: YesNoBorderlineSchema,
  reason: z.string().nullish(),
});

export const VerdictsSchema = z.object({
  verdicts: z.array(FaithfulnessVerdictSchema),
});

export const FaithfulnessScoreReasonSchema = z.object({ reason: z.string() });

export type FaithfulnessVerdict = z.infer<typeof FaithfulnessVerdictSchema>;
