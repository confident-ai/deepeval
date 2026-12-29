// Runs classifiers on a test case, beside its metrics.

import {
  BaseClassifier,
  type Classification,
} from "@/classifiers/base-classifier";
import { Classifier } from "@/classifiers/classifier";
import type { CacheConfig, ErrorConfig } from "@/evaluate/configs";
import {
  cacheClassifications,
  ensureCacheFlushedOnExit,
  getCachedClassifications,
} from "@/evaluate/test-run/cache";
import type { AnyTestCase } from "@/evaluate/types";
import { mapWithConcurrency } from "@/env-flags";
import { canCopyInstance } from "@/metrics/copy";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";

/** Whether test cases can run at the same time, each with a copy of its own. */
export function canCopyClassifier(classifier: BaseClassifier): boolean {
  const hasOwnCopy = ![
    BaseClassifier.prototype.copy,
    Classifier.prototype.copy,
  ].includes(classifier.copy);
  return hasOwnCopy || canCopyInstance(classifier);
}

export async function classifyTestCase(
  testCase: AnyTestCase,
  classifiers: BaseClassifier[],
  options: {
    errorCfg: Required<ErrorConfig>;
    cacheCfg: Required<CacheConfig>;
    maxConcurrent: number;
    onDone: () => void;
  },
): Promise<Classification[]> {
  const results = await mapWithConcurrency(
    classifiers,
    options.maxConcurrent,
    async (classifier) => {
      try {
        return await classifyOnce(testCase, classifier, options);
      } finally {
        options.onDone();
      }
    },
  );
  return results.flat();
}

async function classifyOnce(
  testCase: AnyTestCase,
  classifier: BaseClassifier,
  options: {
    errorCfg: Required<ErrorConfig>;
    cacheCfg: Required<CacheConfig>;
  },
): Promise<Classification[]> {
  const { errorCfg, cacheCfg } = options;
  const expected = testCase.expectedLabels?.[classifier.name];
  classifier.reset();

  const cached = cacheCfg.useCache
    ? getCachedClassifications(testCase, classifier)
    : null;
  if (cached) {
    const [first] = cached;
    classifier.classifications = cached.filter(
      ({ label }) => label !== undefined,
    );
    classifier.label = first.label;
    classifier.reason = first.reason;
    classifier.inputTokens = first.inputTokenCount;
    classifier.outputTokens = first.outputTokenCount;
    return toClassifications(classifier, expected);
  }

  try {
    const label = await withoutAutomaticTracing(() =>
      classifier.classify(testCase),
    );
    // Without types, a classifier of the user's own can return `null`.
    classifier.label = label ?? undefined;
  } catch (error) {
    if (!errorCfg.ignoreErrors) throw error;
    classifier.error = error instanceof Error ? error.message : String(error);
    classifier.label = undefined;
  }
  const classifications = toClassifications(classifier, expected);
  if (cacheCfg.writeCache && classifier.error === undefined) {
    cacheClassifications(testCase, classifier, classifications);
    ensureCacheFlushedOnExit();
  }
  return classifications;
}

/** One for each label it gave, or a single one without a label. */
function toClassifications(
  classifier: BaseClassifier,
  expectedLabel: string | string[] | undefined,
): Classification[] {
  const { name, error } = classifier;
  const success = classifier.isSuccessful(expectedLabel);
  const assigned = error === undefined ? classifier.classifications : [];
  const classifications: Classification[] = assigned.length
    ? assigned
    : [
        {
          name,
          label: error === undefined ? classifier.label : undefined,
          reason: error === undefined ? classifier.reason : undefined,
          evidence: [],
        },
      ];
  return classifications.map((classification, i) => ({
    ...classification,
    name,
    expectedLabel,
    success,
    // These are for all of them together.
    ...(i === 0 && {
      evaluationModel: classifier.evaluationModel,
      error,
      evaluationCost: classifier.evaluationCost,
      inputTokenCount: classifier.inputTokens,
      outputTokenCount: classifier.outputTokens,
    }),
  }));
}
