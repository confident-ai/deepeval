// Matching what the judge answers to a label.

import {
  NONE_LABEL,
  normalizeLabel,
  type Label,
} from "@/classifiers/base-classifier";

export function normalizeLabels(labels: readonly (string | Label)[]): Label[] {
  if (!labels?.length)
    throw new Error(
      "A classifier needs at least one label, or a 'labelDiscoveryConfig' to discover them.",
    );
  const normalized = labels.map((label): Label => {
    if (typeof label === "string") return { name: label.trim() };
    if (typeof label?.name !== "string")
      throw new TypeError("Labels must be strings, or have a 'name'.");
    return { name: label.name.trim(), description: label.description };
  });
  const seen = new Set<string>();
  const duplicates = new Set<string>();
  for (const { name } of normalized) {
    const key = name.trim().toLowerCase();
    if (!key) throw new Error("Label names cannot be empty.");
    // It would look the same as the judge finding no label.
    if (key === NONE_LABEL.toLowerCase())
      throw new Error(
        `'${name}' cannot be used as a label name. If you want a 'no classification' outcome, set 'allowNone' instead.`,
      );
    if (seen.has(key)) duplicates.add(key);
    seen.add(key);
  }
  if (duplicates.size)
    throw new Error(
      `Duplicate labels (case-insensitive): ${[...duplicates].sort().join(", ")}.`,
    );
  return normalized;
}

export const formatLabels = (labels: Label[]) =>
  labels
    .map(({ name, description }) =>
      description ? `- ${name}: ${description}` : `- ${name}`,
    )
    .join("\n");

/** `undefined` when the answer isn't one of the labels. */
export function resolveLabel(
  raw: string,
  labels: Label[],
  allowNone: boolean,
): string | undefined {
  const candidate = raw.trim();
  if (candidate.toUpperCase() === NONE_LABEL)
    return allowNone ? NONE_LABEL : undefined;
  const exact = labels.find(({ name }) => name === candidate);
  return (exact ?? findByName(candidate, labels))?.name;
}

export function findByName(name: string, labels: Label[]): Label | undefined {
  const wanted = normalizeLabel(name);
  return labels.find((label) => normalizeLabel(label.name) === wanted);
}

export interface ResolvedLabel {
  /** `candidate` for one discovered earlier, and `none` when none fits. */
  origin: "declared" | "candidate" | "new" | "none";
  name: string;
  /** Of a candidate or a new label. */
  description?: string;
}

const NO_LABEL: ResolvedLabel = { origin: "none", name: NONE_LABEL };

/** Match an answer that can be a new label. `undefined` when it's unusable. */
export function resolveSuggestedLabel(options: {
  raw: string;
  description?: string;
  reason: string;
  labels: Label[];
  candidates: Label[];
  allowNone: boolean;
  classifierName: string;
  /** What was classified, such as `trace`. */
  subject: string;
}): ResolvedLabel | undefined {
  const { raw, labels, candidates, allowNone, subject } = options;
  const existing = resolveLabel(raw, labels, allowNone);
  if (existing === NONE_LABEL) return NO_LABEL;
  if (existing !== undefined) return { origin: "declared", name: existing };
  const name = raw.trim();
  if (
    !name ||
    name.toUpperCase() === NONE_LABEL ||
    saysNothingApplies(name, options.classifierName)
  )
    return allowNone ? NO_LABEL : undefined;
  const candidate = findByName(name, candidates);
  if (candidate) return { origin: "candidate", ...candidate };
  return {
    origin: "new",
    name,
    description:
      options.description?.trim() ||
      describeFrom(name, options.reason, subject),
  };
}

function describeFrom(name: string, reason: string, subject: string): string {
  let detail =
    reason.trim().replace(/\.+$/, "") || `the evidence shows "${name}"`;
  // To fit after "Traces where", unless it starts with an acronym.
  if (!/^.\p{Lu}/u.test(detail))
    detail = detail[0].toLowerCase() + detail.slice(1);
  return `${subject[0].toUpperCase()}${subject.slice(1)}s where ${detail}. Does not apply when supporting evidence is absent.`;
}

const ABSENCE_NAMES = new Set([
  "none",
  "n/a",
  "na",
  "nothing",
  "other",
  "others",
  "unknown",
  "unclassified",
  "uncategorized",
  "not applicable",
  "miscellaneous",
  "none found",
]);

/** Whether a proposed name, such as "No Topic", isn't really a label. */
export function saysNothingApplies(
  name: string,
  classifierName: string,
): boolean {
  const words = (text: string) =>
    text.toLowerCase().split(/\s+/).filter(Boolean).join(" ");
  const normalized = words(name);
  if (ABSENCE_NAMES.has(normalized)) return true;
  // One plural "s" only, so "access" stays whole.
  const singular = words(classifierName)
    .replace(/s$/, "")
    .replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return (
    singular !== "" &&
    new RegExp(
      `^(?:no|none|without) (?:[\\p{L}\\p{N}_]+ ){0,2}${singular}(?:s|es)?(?: [\\p{L}\\p{N}_]+)?$`,
      "u",
    ).test(normalized)
  );
}

const NOUN =
  "(?:trace|content|interaction|conversation|input|output|data|message|payload|json|response|record|log)";
const VERB =
  "(?:shows|contains|reports|says|indicates|reveals|describes|presents|returns|is|reflects|demonstrates|depicts)";
const ADVERB =
  "(?:only|just|merely|simply|essentially|primarily|mostly|mainly)";
const ABOUT_THE_CONTENT = new RegExp(
  "^\\s*(?:" +
    [
      `the content of the ${NOUN}\\s+${VERB}\\s+(?:that\\s+)?`,
      `the ${NOUN}(?:\\s+${ADVERB})?\\s+${VERB}\\s+(?:that\\s+|a\\s+|an\\s+|only\\s+|just\\s+)?`,
      `the only (?:visible\\s+|actual\\s+|real\\s+)?${NOUN}\\s+${VERB}\\s+`,
      `(?:according to|based on|looking at|from) the ${NOUN}[,:]?\\s*`,
    ].join("|") +
    ")",
  "i",
);
const MIN_CLEANED_LENGTH = 10;

/** Drop an opening such as "The trace shows that". */
export function cleanReason(reason: string): string {
  const original = reason.trim();
  const cleaned = original.replace(ABOUT_THE_CONTENT, "").trim();
  if (cleaned === original || cleaned.length < MIN_CLEANED_LENGTH)
    return original;
  return cleaned[0].toUpperCase() + cleaned.slice(1);
}
