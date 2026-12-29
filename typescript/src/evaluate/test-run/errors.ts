import type { Classification } from "@/classifiers/base-classifier";
import { MetricData } from "@/evaluate/types";

export function buildFailureMessage(
  metricsData: MetricData[],
  classifications: Classification[] = [],
): string {
  // A score-only metric never failed — it had no verdict to give.
  const failed = metricsData.filter(
    (m) => !m.skipped && (m.error != null || m.success === false),
  );
  const parts = failed.map(
    (m) =>
      `${m.name} (score: ${m.score}, threshold: ${m.threshold}, ` +
      `strict: ${m.strictMode}, error: ${m.error}, reason: ${m.reason}` +
      `${m.flaky ? ", flaky: true" : ""})`,
  );
  const wrong = classifications.filter(({ success }) => success === false);
  // Several labels from one classifier are judged together.
  for (const name of new Set(wrong.map((each) => each.name))) {
    const own = wrong.filter((each) => each.name === name);
    const labels = own.map(({ label }) => label ?? "none").join(", ");
    const [{ expectedLabel, error, reason }] = own;
    parts.push(
      `${name} (label: ${labels}, expected: ${[expectedLabel].flat().join(", ")}, ` +
        `error: ${error}, reason: ${reason})`,
    );
  }
  const kinds = [
    (failed.length > 0 || wrong.length === 0) && "Metrics",
    wrong.length > 0 && "Classifiers",
  ].filter(Boolean);
  const kind = kinds.length > 1 ? "Metrics and classifiers" : kinds[0];
  return `${kind}: ${parts.join(", ")} failed.`;
}
