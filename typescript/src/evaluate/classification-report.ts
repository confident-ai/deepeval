// How classifications are shown in the terminal and in report files.

import type { Classification } from "@/classifiers/base-classifier";
import type { TestResult } from "@/evaluate/types";

export const CLASSIFICATION_HEADERS = [
  "Status",
  "Classifier",
  "Label",
  "Expected",
  "Reason",
];
export const CLASSIFIER_SUMMARY_HEADERS = [
  "Classifier",
  "Labels",
  "Pass Rate",
  "Errors",
  "Total",
];

export type ClassificationStatus = "ERROR" | "NONE" | "PASS" | "FAIL";

function statusOf({ error, success }: Classification): ClassificationStatus {
  if (error) return "ERROR";
  if (success === undefined) return "NONE";
  return success ? "PASS" : "FAIL";
}

const labelOf = ({ label, error }: Classification) =>
  label ?? (error ? "N/A" : "none");

export const classificationRow = (classification: Classification) => ({
  status: statusOf(classification),
  name: classification.name,
  label: labelOf(classification),
  expected: [classification.expectedLabel ?? "N/A"].flat().join(", ") || "none",
  reason: classification.reason ?? classification.error ?? "N/A",
});

export const countClassifiers = (classifications: Classification[]): number =>
  new Set(classifications.map(({ name }) => name)).size;

/** Which labels each classifier gave, and how many were as expected. */
export function classifierSummary(testResults: TestResult[]): string[][] {
  const names = new Set(
    testResults.flatMap(({ classifications }) =>
      (classifications ?? []).map(({ name }) => name),
    ),
  );
  return [...names].map((name) => {
    const cases = testResults
      .map(({ classifications }) =>
        (classifications ?? []).filter((each) => each.name === name),
      )
      .filter((own) => own.length > 0);
    const labels = new Map<string, number>();
    for (const each of cases.flat())
      if (!each.error)
        labels.set(labelOf(each), (labels.get(labelOf(each)) ?? 0) + 1);
    const count = (matches: (first: Classification) => boolean) =>
      cases.filter(([first]) => matches(first)).length;
    const passed = count(({ success }) => success === true);
    const failed = count(({ success }) => success === false);
    const rate = ((passed / (passed + failed)) * 100).toFixed(2);
    return [
      name,
      [...labels]
        .sort(([a, x], [b, y]) => y - x || a.localeCompare(b))
        .map(([label, total]) => `${label}=${total}`)
        .join(", ") || "N/A",
      passed + failed > 0
        ? `${rate}% | passed=${passed} | failed=${failed}`
        : "N/A",
      String(count(({ error }) => !!error)),
      String(cases.length),
    ];
  });
}
