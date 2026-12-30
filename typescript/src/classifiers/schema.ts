// What the judge is asked to return. `z.preprocess` accepts what it often gets
// slightly wrong, while still describing the right shape to the model.

import { z, type ZodType } from "zod";

const text = z.preprocess(
  (value) => (value == null ? "" : String(value)),
  z.string(),
);
const index = z.preprocess(
  (value) =>
    value == null || value === ""
      ? null
      : typeof value === "string"
        ? Number(value)
        : value,
  z.number().nullable(),
);
const confidence = z.preprocess(
  (value) =>
    typeof value === "string" && value.trim() ? Number(value) : value,
  z.number().refine((value) => value >= 0 && value <= 1),
);

const keepValid = (items: unknown, schema: ZodType): unknown[] =>
  Array.isArray(items)
    ? items.filter((item) => schema.safeParse(item).success)
    : [];

const EvidenceItemSchema = z.object({
  field: z.string(),
  quote: z.string(),
  note: text,
  span_index: index,
  turn_index: index,
});
export type EvidenceItem = z.infer<typeof EvidenceItemSchema>;

export interface ClassificationResult {
  label: string;
  reason: string;
  new_label_description?: string | null;
  evidence?: EvidenceItem[];
}

const base = { label: z.string(), reason: text };
const evidence = z.preprocess(
  (items) => keepValid(items, EvidenceItemSchema),
  z.array(EvidenceItemSchema),
);
const newLabelDescription = z.preprocess((value) => {
  const description = value == null ? "" : String(value).trim();
  return ["", "null", "none"].includes(description.toLowerCase())
    ? null
    : description;
}, z.string().nullable());

function resultSchema(options: {
  suggests: boolean;
  cites: boolean;
}): ZodType<ClassificationResult> {
  const { suggests, cites } = options;
  if (suggests && cites)
    return z.object({
      ...base,
      new_label_description: newLabelDescription,
      evidence,
    });
  if (suggests)
    return z.object({ ...base, new_label_description: newLabelDescription });
  return cites ? z.object({ ...base, evidence }) : z.object(base);
}

export interface ClassificationResults {
  labels: ClassificationResult[];
}

/** One result, or with `multiLabel`, a list of them under `labels`. */
export function classificationSchema(options: {
  suggests: boolean;
  cites: boolean;
  multiLabel: boolean;
}): ZodType<ClassificationResult | ClassificationResults> {
  const item = resultSchema(options);
  // With no label, the answer is one the judge couldn't give, not an unreadable
  // one.
  if (!options.multiLabel && !options.suggests && !options.cites)
    return z.object({ ...base, label: text });
  if (!options.multiLabel) return item;
  return z.preprocess(
    (data) => {
      if (data === null || typeof data !== "object") return data;
      const { labels } = data as { labels?: unknown };
      // The judge can answer with a single one, outside of a list.
      const answers = labels === undefined && "label" in data ? [data] : labels;
      if (!Array.isArray(answers)) return data;
      const read = answers.map((answer) =>
        typeof answer === "string" ? { label: answer } : answer,
      );
      const valid = keepValid(read, item);
      // None that can be read isn't the same as none that fits, so it has to
      // fail, for the judge to be asked again.
      return { ...data, labels: valid.length ? valid : read };
    },
    z.object({ labels: z.array(item) }),
  );
}

export const LabelMergeSchema = z.object({
  same_as: z.string().nullish(),
  reason: text,
});

export interface LabelReview {
  confidence: number;
  explanation: string;
}

/** How a classifier's labels are reviewed. */
export interface ReviewSchema {
  schema: ZodType<{ confidence: number; reason: string }>;
  /** What to tell the user about a label the review dropped. */
  explain: (review: Record<string, unknown>) => string;
}

export const LABEL_REVIEW: ReviewSchema = {
  schema: z.object({ summary: text, confidence, reason: text }),
  explain: ({ reason }) => String(reason),
};

export const ISSUE_REVIEW: ReviewSchema = {
  schema: z.object({
    agent_behavior: text,
    harm_done: text,
    agent_instruction: text,
    confidence,
    reason: text,
  }),
  explain: ({ agent_instruction, reason }) => {
    const instruction = String(agent_instruction).trim().replace(/\.+$/, "");
    return [
      instruction && `The agent was told to do this: "${instruction}".`,
      String(reason),
    ]
      .filter(Boolean)
      .join(" ");
  },
};

export const CandidateLabelsSchema = z.object({
  labels: z.array(z.object({ name: z.string(), description: z.string() })),
});
