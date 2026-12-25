import { z } from "zod";
import { YesNoBorderlineSchema } from "@/metrics/verdict";

export const StatementsSchema = z.object({
  statements: z.array(z.string()),
});

export const AnswerRelevancyVerdictSchema = z.object({
  verdict: YesNoBorderlineSchema,
  reason: z.string().nullish(),
});

export const VerdictsSchema = z.object({
  verdicts: z.array(AnswerRelevancyVerdictSchema),
});

export const AnswerRelevancyScoreReasonSchema = z.object({
  reason: z.string(),
});

export type AnswerRelevancyVerdict = z.infer<
  typeof AnswerRelevancyVerdictSchema
>;
