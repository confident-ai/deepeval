// Checks that the passages the judge quoted are really in what it was shown.

import type {
  ClassifiableTestCase,
  Evidence,
} from "@/classifiers/base-classifier";
import type { ClassificationPrompt } from "@/classifiers/classifier";
import { fieldsOf } from "@/classifiers/content";
import type { EvidenceItem } from "@/classifiers/schema";
import { serialize, type JsonObject } from "@/classifiers/serialize";
import { pythonJson } from "@/models/system-one/limits";
import { pyRepr } from "@/templates/resolver";
import { ConversationalTestCase } from "@/test-case";

const MIN_QUOTE_CHARS = 8;
const MARKER_AT_END = /…?\[truncated\][\s"'\\,}\]]*$/i;
const MARKER = /…?\[truncated\]/i;
const CLAIMS_TRUNCATION =
  /truncat|cut[ -]?off|cut short|incomplete (?:output|response|content)/i;

export const TRUNCATION_MARKER_REASON =
  'The only problem found was the "…[truncated]" marker added where long ' +
  "fields are shortened, which is not part of the application's output.";

const TURN_FIELDS = ["content", "retrieval_context", "tools_called"];
const TRACE_FIELDS = [
  "input",
  "output",
  "error",
  "tools_called",
  "retrieval_context",
  "context",
];

/** The fields the judge may quote from. */
export function citableFields(testCase: ClassifiableTestCase): string[] {
  if (testCase instanceof ConversationalTestCase)
    return [...new Set([...TURN_FIELDS, ...Object.keys(fieldsOf(testCase))])];
  if (testCase._traceDict != null) return TRACE_FIELDS;
  return Object.keys(fieldsOf(testCase));
}

/**
 * Whether a label about cut-off content is only there because of the marker
 * left where long fields are shortened.
 */
export function blamesTruncationMarker(
  label: string,
  description: string | undefined,
  reason: string,
  evidence: EvidenceItem[],
): boolean {
  const claim = `${label} ${description ?? ""} ${reason}`.replace(
    new RegExp(MARKER, "gi"),
    "",
  );
  const citesMarker =
    MARKER.test(reason) ||
    (evidence.length > 0 &&
      evidence.every(({ quote }) => MARKER_AT_END.test(quote.trim())));
  return CLAIMS_TRUNCATION.test(claim) && citesMarker;
}

interface Source {
  field: string;
  /** The field in every form the judge could have copied it from. */
  texts: string[];
  turnIndex?: number;
  spanIndex?: number;
}

export function verifyEvidence(
  items: EvidenceItem[],
  testCase: ClassifiableTestCase,
  prompt: ClassificationPrompt,
  limits: { maxItems: number; maxQuoteChars: number },
): Evidence[] {
  const sources = sourcesFor(testCase, prompt);
  const verified: Evidence[] = [];
  for (const item of items) {
    if (verified.length === limits.maxItems) break;
    const quote = item.quote
      .trim()
      .replace(MARKER_AT_END, "")
      .trimEnd()
      .slice(0, limits.maxQuoteChars);
    if (!quote) continue;
    const cited = sources.filter(
      ({ field, turnIndex, spanIndex }) =>
        field === item.field &&
        turnIndex === (item.turn_index ?? undefined) &&
        spanIndex === (item.span_index ?? undefined),
    );
    const found =
      quote.length < MIN_QUOTE_CHARS
        ? // Short enough to be anywhere, so only where it's said to be.
          findExactly(quote, cited)
        : findSource(quote, [...cited, ...sources]);
    verified.push({
      field: found?.source.field ?? item.field,
      quote: found?.quote ?? quote,
      note: item.note.trim(),
      turnIndex: found?.source.turnIndex,
      spanIndex: found?.source.spanIndex,
      matched: found !== undefined,
    });
  }
  return verified;
}

function sourcesFor(
  testCase: ClassifiableTestCase,
  { shown, evidenceFields: fields }: ClassificationPrompt,
): Source[] {
  if (testCase instanceof ConversationalTestCase) {
    const turns = Array.isArray(shown) ? shown : [];
    return [
      ...sourcesIn(fieldsOf(testCase), fields),
      ...turns.flatMap((turn) =>
        sourcesIn(turn, fields, { turnIndex: turn.index }),
      ),
    ];
  }
  if (testCase._traceDict == null) return sourcesIn(fieldsOf(testCase), fields);
  if (typeof shown === "string")
    return fields.map((field) => ({ field, texts: [shown] }));
  if (!shown || Array.isArray(shown)) return [];
  const spans: JsonObject[] = shown.spans ?? [];
  return [
    ...sourcesIn(shown, fields),
    ...spans.flatMap((span) =>
      sourcesIn(span, fields, { spanIndex: span.index }),
    ),
  ];
}

const sourcesIn = (
  values: JsonObject,
  fields: string[],
  position: Pick<Source, "turnIndex" | "spanIndex"> = {},
): Source[] =>
  fields
    .filter((field) => values[field] != null)
    .map((field) => ({ field, texts: textsOf(values[field]), ...position }));

function textsOf(value: unknown): string[] {
  if (typeof value === "string") return [value];
  const json = serialize(value);
  const items = Array.isArray(value)
    ? value.map((item) => (typeof item === "string" ? item : pyRepr(item)))
    : [];
  return [...items, pyRepr(value), pythonJson(JSON.parse(json)), json];
}

function findExactly(quote: string, sources: Source[]) {
  const source = sources.find(({ texts }) =>
    texts.some((text) => text.includes(quote)),
  );
  return source && { quote, source };
}

function findSource(
  quote: string,
  sources: Source[],
): { quote: string; source: Source } | undefined {
  const unescaped = quote
    .replaceAll("\\n", "\n")
    .replaceAll("\\r", "\r")
    .replaceAll("\\t", "\t")
    .replaceAll('\\"', '"');
  const variants = [...new Set([quote, unescaped])];
  for (const source of sources) {
    const match = variants.find((variant) => isIn(variant, source.texts));
    if (match !== undefined) return { quote: match, source };
  }
  return undefined;
}

function isIn(quote: string, texts: string[]): boolean {
  if (texts.some((text) => text.includes(quote))) return true;
  const squash = (text: string) => text.replace(/\s+/g, "");
  const squashed = squash(quote);
  return (
    squashed !== "" && texts.some((text) => squash(text).includes(squashed))
  );
}
