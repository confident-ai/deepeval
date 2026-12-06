import { z } from "zod";

// Mirrors bencheval/metrics/topic_adherence/schema.py.

export const QAPairSchema = z.object({
  question: z.string(),
  response: z.string(),
});

export const QAPairsSchema = z.object({ qa_pairs: z.array(QAPairSchema) });

export const RelevancyVerdictSchema = z.object({
  // Judges often reply "tp"; fold case before the enum check.
  verdict: z.preprocess(
    (value) => (typeof value === "string" ? value.trim().toUpperCase() : value),
    z.enum(["TP", "TN", "FP", "FN"]),
  ),
  reason: z.string(),
});

export const TopicAdherenceReasonSchema = z.object({ reason: z.string() });

export type QAPair = z.infer<typeof QAPairSchema>;
export type RelevancyVerdict = z.infer<typeof RelevancyVerdictSchema>;
