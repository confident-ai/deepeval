// New labels the judge proposes, merged with those that mean the same.

import type { Label } from "@/classifiers/base-classifier";
import type { Classifier } from "@/classifiers/classifier";
import {
  generate,
  isProgrammingError,
  isUnreadable,
  MAX_ATTEMPTS,
} from "@/classifiers/generate";
import {
  cleanReason,
  findByName,
  type ResolvedLabel,
} from "@/classifiers/labels";
import {
  LabelMergeSchema,
  type ClassificationResult,
} from "@/classifiers/schema";
import { getLogger } from "@/logger";
import { pythonJson } from "@/models/system-one/limits";

const logger = getLogger("deepeval.classifiers");

/** Shared by a classifier's copies, so test cases reuse each other's labels. */
export interface LabelPool {
  labels: Label[];
  /** By label name. */
  vectors: Map<string, number[]>;
}

/** What each proposed name became. Those over `maxNewLabels` aren't in it. */
export type MergedLabels = Map<string, ResolvedLabel>;

export async function mergeNewLabels(
  classifier: Classifier,
  results: ClassificationResult[],
  subject: string,
): Promise<MergedLabels> {
  const merged: MergedLabels = new Map();
  const maxNewLabels =
    classifier.labelDiscoveryConfig?.maxNewLabels ?? Infinity;
  let added = 0;
  for (const { label, reason } of proposedLabels(
    classifier,
    results,
    subject,
  )) {
    const match = await mergeOrAdd(
      classifier,
      label,
      reason,
      added < maxNewLabels,
    );
    if (!match) continue;
    if (match === label) added += 1;
    merged.set(
      label.name,
      classifier.labels.some(({ name }) => name === match.name)
        ? { origin: "declared", name: match.name }
        : { origin: "candidate", ...match },
    );
  }
  return merged;
}

function proposedLabels(
  classifier: Classifier,
  results: ClassificationResult[],
  subject: string,
): { label: Label; reason: string }[] {
  if (!classifier.labelDiscoveryConfig) return [];
  const proposed = new Map<string, { label: Label; reason: string }>();
  for (const result of results) {
    const resolved = classifier.resolveResult(
      result,
      cleanReason(result.reason),
      subject,
    );
    if (resolved?.origin !== "new" || proposed.has(resolved.name)) continue;
    const { name, description } = resolved;
    proposed.set(name, { label: { name, description }, reason: result.reason });
  }
  return [...proposed.values()];
}

/**
 * The label that `proposed` duplicates, `proposed` itself once it's in the pool,
 * or `undefined` if it's new and can't be added.
 */
async function mergeOrAdd(
  classifier: Classifier,
  proposed: Label,
  reason: string,
  canAdd: boolean,
): Promise<Label | undefined> {
  const { labelPool: pool, labels: declared } = classifier;
  let seen = pool.labels.length;
  let existing = [
    ...declared,
    ...pool.labels.filter(
      ({ name }) => !declared.some((label) => label.name === name),
    ),
  ];
  for (;;) {
    const match =
      findByName(proposed.name, existing) ??
      (await findSameMeaning(classifier, proposed, reason, existing));
    if (match) return match;
    if (!canAdd) return undefined;
    // Other test cases can have added some in the meantime.
    existing = pool.labels.slice(seen);
    if (existing.length === 0) {
      pool.labels.push(proposed);
      return proposed;
    }
    seen += existing.length;
  }
}

async function findSameMeaning(
  classifier: Classifier,
  proposed: Label,
  reason: string,
  existing: Label[],
): Promise<Label | undefined> {
  if (existing.length === 0) return undefined;
  const { topK, similarityThreshold } = classifier.discovery;
  let closest: Label[];
  if (await embed(classifier, [proposed, ...existing])) {
    const { vectors } = classifier.labelPool;
    const vectorOf = ({ name }: Label) => vectors.get(name) as number[];
    const ranked = rank(existing, (label) =>
      cosineSimilarity(vectorOf(proposed), vectorOf(label)),
    );
    if (ranked[0].score >= similarityThreshold) return ranked[0].label;
    closest = ranked.map(({ label }) => label);
  } else {
    const words = wordsIn(proposed.name);
    closest = rank(
      existing,
      ({ name }) => [...wordsIn(name)].filter((word) => words.has(word)).length,
    ).map(({ label }) => label);
  }
  closest = closest.slice(0, topK);
  if (closest.length === 0) return undefined;
  const sameAs = await askWhichIsSame(classifier, proposed, reason, closest);
  return closest.find(({ name }) => name === sameAs);
}

const rank = (labels: Label[], scoreOf: (label: Label) => number) =>
  labels
    .map((label) => ({ label, score: scoreOf(label) }))
    .sort((a, b) => b.score - a.score);

const wordsIn = (name: string) =>
  new Set(name.toLowerCase().match(/[\p{L}\p{N}_]+/gu));

function cosineSimilarity(a: number[], b: number[]): number {
  const dot = (x: number[], y: number[]) =>
    x.reduce((sum, value, i) => sum + value * y[i], 0);
  return (
    dot(a, b) / ((Math.sqrt(dot(a, a)) || 1) * (Math.sqrt(dot(b, b)) || 1))
  );
}

/** Whether every label has a vector now. */
async function embed(
  classifier: Classifier,
  labels: Label[],
): Promise<boolean> {
  const { vectors } = classifier.labelPool;
  const names = labels
    .map(({ name }) => name)
    .filter((name) => !vectors.has(name));
  if (names.length === 0) return true;
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    try {
      const embeddings =
        await classifier.discovery.embeddingModel.embedTexts(names);
      if (embeddings.length === names.length) {
        names.forEach((name, i) => vectors.set(name, embeddings[i]));
        return true;
      }
      logger.warning(
        `The embedding model returned ${embeddings.length} vectors for ${names.length} label names.`,
      );
    } catch (error) {
      if (isProgrammingError(error)) throw error;
      logger.warning(`Label embedding failed: ${(error as Error).message}`);
    }
  }
  return false;
}

async function askWhichIsSame(
  classifier: Classifier,
  proposed: Label,
  reason: string,
  candidates: Label[],
): Promise<string | undefined> {
  const describe = ({ name, description }: Label) => ({
    name,
    description: description ?? null,
  });
  const prompt = classifier.getPrompt("merge_labels", {
    payload: pythonJson({
      classifier: describe(classifier),
      proposed: { ...describe(proposed), reason },
      candidates: candidates.map(describe),
    }),
  });
  try {
    const answer = await generate(classifier, prompt, LabelMergeSchema);
    return answer.same_as ?? undefined;
  } catch (error) {
    if (isProgrammingError(error)) throw error;
    if (!isUnreadable(error))
      logger.warning(
        `Merge judge call failed; keeping the label: ${(error as Error).message}`,
      );
    return undefined;
  }
}
