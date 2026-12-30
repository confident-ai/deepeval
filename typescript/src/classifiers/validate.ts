import {
  BaseClassifier,
  normalizeLabel,
  NONE_LABEL,
  type ClassifiableTestCase,
} from "@/classifiers/base-classifier";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";

const logger = getLogger("deepeval.classifiers");

/** Finds what's wrong with a run's classifiers before any judge is called. */
export function validateClassifiers(
  testCases: ClassifiableTestCase[],
  classifiers: BaseClassifier[],
): void {
  if (classifiers.length === 0) return;
  const byName = new Map<string, BaseClassifier>();
  for (const classifier of classifiers) {
    if (!(classifier instanceof BaseClassifier))
      throw new DeepEvalError(
        "All 'classifiers' must be instances of 'BaseClassifier'.",
      );
    if (byName.has(classifier.name))
      throw new DeepEvalError(
        `Classifier names must be unique within a run, duplicated: ${classifier.name}.`,
      );
    byName.set(classifier.name, classifier);
  }

  const unknown = new Map<string, number>();
  for (const { expectedLabels } of testCases) {
    for (const [name, expected] of Object.entries(expectedLabels ?? {})) {
      const classifier = byName.get(name);
      if (!classifier) {
        unknown.set(name, (unknown.get(name) ?? 0) + 1);
        continue;
      }
      if (Array.isArray(expected) && !classifier.multiLabel)
        throw new DeepEvalError(
          `expectedLabels['${name}'] is a list, but classifier '${name}' assigns one label. Set 'multiLabel' or expect a single label.`,
        );
      if (!classifier.hasFixedLabels) continue;
      const labels = classifier.labels.map((label) => label.name);
      // As `isSuccessful()` compares them.
      const known = new Set(
        [...labels, ...(classifier.allowNone ? [NONE_LABEL] : [])].map(
          normalizeLabel,
        ),
      );
      const invalid = [expected]
        .flat()
        .find((label) => !known.has(normalizeLabel(label)));
      if (invalid !== undefined)
        throw new DeepEvalError(
          `expectedLabels['${name}'] = '${invalid}' is not one of classifier '${name}' labels: ${labels.join(", ")}.`,
        );
    }
  }
  if (unknown.size) {
    const details = [...unknown]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(
        ([name, count]) =>
          `'${name}' (${count} test case${count === 1 ? "" : "s"})`,
      );
    logger.warning(
      `expectedLabels keys matched no classifier in this run: ${details.join(", ")}. These expectations were ignored.`,
    );
  }
}
