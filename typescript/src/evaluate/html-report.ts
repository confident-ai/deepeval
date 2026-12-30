import {
  CLASSIFICATION_HEADERS,
  CLASSIFIER_SUMMARY_HEADERS,
  classificationRow,
  classifierSummary,
} from "@/evaluate/classification-report";
import type { MetricData, TestResult } from "@/evaluate/types";

const STYLE = `
body { margin: 2rem auto; max-width: 70rem; padding: 0 1rem; background: #0f0f14; color: #e6e6ec; font: 15px/1.5 system-ui, sans-serif; }
section { margin: 1rem 0; padding: 1rem; border: 1px solid #34343f; border-radius: 8px; }
section.pass { border-color: #19e3a0; } section.fail { border-color: #ff5f6d; }
h2 { margin: 0 0 .5rem; font-size: 1.1rem; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: .4rem .6rem; border-top: 1px solid #34343f; text-align: left; vertical-align: top; }
td, dd { white-space: pre-wrap; overflow-wrap: anywhere; }
dt { color: #a78bfa; font-weight: 600; } dd { margin: 0 0 .5rem; }
`;

/** Outputs are untrusted: an answer may well contain HTML. */
function escapeHtml(value: unknown): string {
  return String(value).replace(
    /[&<>"']/g,
    (character) => `&#${character.charCodeAt(0)};`,
  );
}

function status(metric: MetricData): string {
  if (metric.skipped) return "⏭️ SKIP";
  if (metric.error) return "⚠️ ERROR";
  if (metric.success === undefined) return "➖ NONE";
  return metric.success ? "✅ PASS" : "❌ FAIL";
}

function table(headers: string[], rows: unknown[][]): string {
  const cells = (tag: string, row: unknown[]) =>
    `<tr>${row.map((cell) => `<${tag}>${escapeHtml(cell)}</${tag}>`).join("")}</tr>`;
  return `<table>${cells("th", headers)}${rows.map((row) => cells("td", row)).join("")}</table>`;
}

function details(result: TestResult): [string, unknown][] {
  if (result.conversational)
    return (result.turns ?? []).map((turn) => [turn.role, turn.content]);
  const fields: [string, unknown][] = [
    ["Input", result.input],
    ["Actual Output", result.actualOutput ?? "None"],
  ];
  if (result.expectedOutput && result.expectedOutput !== "N/A")
    fields.push(["Expected Output", result.expectedOutput]);
  return fields;
}

export function renderHtmlReport(
  results: TestResult[],
  aggregates: string[][],
): string {
  const cases = results.map((result) => {
    const metrics = (result.metricsData ?? []).map((metric) => [
      status(metric),
      metric.name,
      metric.score?.toFixed(2) ?? "N/A",
      metric.threshold?.toFixed(2) ?? "N/A",
      metric.reason ?? metric.error ?? "N/A",
    ]);
    const fields = details(result)
      .map(
        ([name, value]) =>
          `<dt>${escapeHtml(name)}</dt><dd>${escapeHtml(value)}</dd>`,
      )
      .join("");
    const classifications = (result.classifications ?? []).map((each) =>
      Object.values(classificationRow(each)),
    );
    const [style, icon] =
      result.success === undefined
        ? ["", "➖"]
        : result.success
          ? ["pass", "✅"]
          : ["fail", "❌"];
    return (
      `<section class="${style}">` +
      `<h2>${icon} ${escapeHtml(result.name)}</h2>` +
      `<dl>${fields}</dl>` +
      (metrics.length > 0 || classifications.length === 0
        ? table(["Status", "Metric", "Score", "Threshold", "Reason"], metrics)
        : "") +
      (classifications.length > 0
        ? table(CLASSIFICATION_HEADERS, classifications)
        : "") +
      "</section>"
    );
  });
  const summary = aggregates.length
    ? `<section><h2>Aggregate Metrics</h2>${table(["Metric", "Average Score", "Pass Rate", "Total"], aggregates)}</section>`
    : "";
  const classifiers = classifierSummary(results);
  const classifierSection = classifiers.length
    ? `<section><h2>Aggregate Classifiers</h2>${table(CLASSIFIER_SUMMARY_HEADERS, classifiers)}</section>`
    : "";
  return (
    `<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">` +
    `<title>DeepEval Evaluation Results</title><style>${STYLE}</style></head>` +
    `<body><h1>🚀 DeepEval Evaluation Results</h1>${cases.join("\n")}${summary}${classifierSection}</body></html>\n`
  );
}
