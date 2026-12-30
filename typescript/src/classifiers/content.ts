// A test case as the judge is shown it, shortened to fit. The names are Python's,
// which the templates shared with it refer to.

import { jsonable, type JsonObject, serialize } from "@/classifiers/serialize";
import type { ClassifiableTestCase } from "@/classifiers/base-classifier";
import { describeToolCall } from "@/metrics/format-value";
import { pyRepr } from "@/templates/resolver";
import {
  ConversationalTestCase,
  resolveRetrievalContext,
  type LLMTestCase,
  type ToolCall,
} from "@/test-case";

export const TRUNCATION_MARKER = "…[truncated]";
export const MAX_CONTENT_CHARS = 100_000;

const SINGLE_TURN_FIELDS = {
  input: "Input",
  actual_output: "Actual Output",
  expected_output: "Expected Output",
  context: "Context",
  retrieval_context: "Retrieval Context",
  tools_called: "Tools Called",
  expected_tools: "Expected Tools",
};
const MULTI_TURN_FIELDS = {
  scenario: "Scenario",
  expected_outcome: "Expected Outcome",
  user_description: "User Description",
  context: "Context",
  chatbot_role: "Chatbot Role",
};

/** Printed without quotes, like the object it stands for. */
class ShownToolCall {
  private readonly text: string;
  constructor(tool: ToolCall) {
    this.text = describeToolCall(tool);
  }
  toString() {
    return this.text;
  }
  toJSON() {
    return this.text;
  }
}

const isPopulated = (value: unknown) =>
  value != null &&
  value !== "" &&
  !(Array.isArray(value) && value.length === 0);

const populated = (fields: JsonObject): JsonObject =>
  Object.fromEntries(
    Object.entries(fields).filter(([, value]) => isPopulated(value)),
  );

/** What the test case has, by the names the judge knows them by. */
export function fieldsOf(testCase: ClassifiableTestCase): JsonObject {
  if (testCase instanceof ConversationalTestCase)
    return populated({
      scenario: testCase.scenario,
      expected_outcome: testCase.expectedOutcome,
      user_description: testCase.userDescription,
      context: testCase.context,
      chatbot_role: testCase.chatbotRole,
    });
  return populated({
    input: testCase.input,
    actual_output: testCase.actualOutput,
    expected_output: testCase.expectedOutput,
    context: testCase.context,
    retrieval_context: resolveRetrievalContext(testCase.retrievalContext),
    tools_called: testCase.toolsCalled?.map(describeToolCall),
    expected_tools: testCase.expectedTools?.map(describeToolCall),
  });
}

function describeFields(fields: JsonObject, titles: object): string {
  return Object.entries(titles)
    .filter(([name]) => name in fields)
    .map(([name, title]) => {
      const value = fields[name];
      return `${title}:\n${typeof value === "string" ? value : pyRepr(value)}`;
    })
    .join("\n\n");
}

export function singleTurnFields(testCase: LLMTestCase): JsonObject {
  const fields = fieldsOf(testCase);
  if (Object.keys(fields).length === 0)
    throw new Error("Cannot classify an LLMTestCase with no populated fields.");
  return fields;
}

export function describeSingleTurn(
  testCase: LLMTestCase,
  budget: number,
): string {
  const fields = singleTurnFields(testCase);
  const describe = (shown: JsonObject) =>
    describeFields(shown, SINGLE_TURN_FIELDS);
  const whole = describe(fields);
  if (whole.length <= budget) return whole;
  const titles = whole.length - lengthOf(fields, pyRepr);
  return fitText(describe(fitFields(fields, budget - titles, pyRepr)), budget);
}

export const describeConversation = (testCase: ConversationalTestCase) =>
  describeFields(fieldsOf(testCase), MULTI_TURN_FIELDS);

export function turnsOf(testCase: ConversationalTestCase): JsonObject[] {
  if (!testCase.turns?.length)
    throw new Error("Cannot classify a ConversationalTestCase with no turns.");
  return testCase.turns.map((turn) => {
    const { role, content, retrievalContext, toolsCalled, metadata } = turn;
    const fields = {
      role,
      content,
      retrieval_context: resolveRetrievalContext(retrievalContext),
      tools_called: toolsCalled?.map((tool) => new ShownToolCall(tool)),
      metadata:
        metadata && Object.keys(metadata).length > 0 ? metadata : undefined,
    };
    return Object.fromEntries(
      Object.entries(fields).filter(([, value]) => value != null),
    );
  });
}

// ==========================================
// Traces
// ==========================================

const SPAN_FIELD_CHAR_LIMIT = 1500;
const SPAN_LIMIT = 40;
const SPANS_CHAR_BUDGET = 60_000;
const SPAN_PRIORITY = ["llm", "tool", "agent", "retriever"];

/** Lower is kept first. */
function priorityOf(span: JsonObject): number {
  if (span.status === "ERRORED" || span.error) return -1;
  const index = SPAN_PRIORITY.indexOf(String(span.type ?? "").toLowerCase());
  return index === -1 ? SPAN_PRIORITY.length : index;
}

/** The spans' positions, most important first. */
const byPriority = (spans: JsonObject[]) =>
  spans
    .map((span, index) => ({ index, priority: priorityOf(span) }))
    .sort((a, b) => a.priority - b.priority || a.index - b.index)
    .map(({ index }) => index);

export function traceOf(testCase: LLMTestCase): JsonObject {
  const trace = populated({
    name: testCase.name,
    input: testCase.input,
    output: testCase.actualOutput,
    expected_output: testCase.expectedOutput,
    retrieval_context: resolveRetrievalContext(testCase.retrievalContext),
    context: testCase.context,
    tools_called: jsonable(testCase.toolsCalled),
    expected_tools: jsonable(testCase.expectedTools),
  });
  const spans = keepImportantSpans(flatten(testCase._traceDict));
  if (spans.length) trace.spans = spans;
  return trace;
}

function flatten(span: unknown): JsonObject[] {
  if (span === null || typeof span !== "object" || Array.isArray(span))
    return [];
  const source = span as JsonObject;
  const capped = {
    error: source.error,
    input: source.input,
    output: source.output,
    tools_called: source.toolsCalled,
  };
  const shown: JsonObject = {
    name: source.name ?? "",
    type: source.type ?? null,
    status: source.error ? "ERRORED" : "SUCCESS",
  };
  for (const [name, value] of Object.entries(capped)) {
    const text = shortenSpanField(value);
    if (text !== undefined) shown[name] = text;
  }
  const children = Array.isArray(source.children) ? source.children : [];
  return [shown, ...children.flatMap(flatten)];
}

function shortenSpanField(value: unknown): string | undefined {
  if (value == null) return undefined;
  const text = typeof value === "string" ? value : serialize(jsonable(value));
  if (["", "[]", "{}"].includes(text)) return undefined;
  return text.length > SPAN_FIELD_CHAR_LIMIT
    ? text.slice(0, SPAN_FIELD_CHAR_LIMIT) + TRUNCATION_MARKER
    : text;
}

function keepImportantSpans(spans: JsonObject[]): JsonObject[] {
  const kept = byPriority(spans).slice(0, SPAN_LIMIT);
  const sizeOf = (index: number) => serialize(spans[index]).length;
  let total = kept.reduce((sum, index) => sum + sizeOf(index), 0);
  while (kept.length && total > SPANS_CHAR_BUDGET)
    total -= sizeOf(kept.pop() as number);
  return kept
    .sort((a, b) => a - b)
    .map((index) => ({ index: index + 1, ...spans[index] }));
}

// ==========================================
// Fitting a budget of characters
// ==========================================

export function fitText(text: string, budget: number): string {
  if (text.length <= budget) return text;
  const kept = Math.max(budget - TRUNCATION_MARKER.length, 0);
  return text.slice(0, kept) + TRUNCATION_MARKER;
}

type Show = (value: unknown) => string;

const shownAs = (value: unknown, show: Show) =>
  typeof value === "string" ? value : show(value);

const lengthOf = (fields: JsonObject, show: Show) =>
  Object.values(fields).reduce<number>(
    (sum, value) => sum + shownAs(value, show).length,
    0,
  );

/**
 * Shortens the longest fields, so that one long field, such as a document in the
 * input, doesn't push out the answer that's being judged.
 */
export function fitFields(
  fields: JsonObject,
  budget: number,
  show: Show,
): JsonObject {
  if (lengthOf(fields, show) <= budget) return fields;
  const texts = Object.entries(fields)
    .map(([name, value]) => ({ name, text: shownAs(value, show) }))
    .sort((a, b) => a.text.length - b.text.length);
  const fitted = { ...fields };
  let left = Math.max(budget, 0);
  texts.forEach(({ name, text }, i) => {
    // What the shorter ones didn't need goes to the longer ones.
    const share = Math.floor(left / (texts.length - i));
    if (text.length > share) fitted[name] = fitText(text, share);
    left -= Math.min(text.length, share);
  });
  return fitted;
}

/** Drops the least important spans. Text when that isn't enough. */
export function fitTrace(
  trace: JsonObject,
  budget: number,
): JsonObject | string {
  if (serialize(trace).length <= budget) return trace;
  const { spans, ...rest } = trace;
  if (!Array.isArray(spans)) return fitText(serialize(trace), budget);
  const dropped = new Set<number>();
  for (const index of byPriority(spans).reverse()) {
    dropped.add(index);
    const remaining = spans.filter((_span, i) => !dropped.has(i));
    const fitted = remaining.length ? { ...rest, spans: remaining } : rest;
    if (serialize(fitted).length <= budget) return fitted;
  }
  const names = serialize(rest).length - lengthOf(rest, serialize);
  const fitted = fitFields(rest, budget - names, serialize);
  return serialize(fitted).length <= budget
    ? fitted
    : fitText(serialize(fitted), budget);
}

/** Drops the earliest turns, and then the ends of what the last one has. */
export function fitTurns(turns: JsonObject[], budget: number): JsonObject[] {
  // Each turn's own length, plus the ", " or bracket beside it.
  const sizes = turns.map((turn) => pyRepr(turn).length + 2);
  let total = sizes.reduce((sum, size) => sum + size, 0);
  let first = 0;
  while (first < turns.length - 1 && total > budget) total -= sizes[first++];
  const kept = turns.slice(first);
  const last = kept[kept.length - 1];
  if (last && total > budget) {
    const { index, role, ...rest } = last;
    kept[kept.length - 1] = {
      ...(index !== undefined && { index }),
      role,
      ...fitFields(rest, lengthOf(rest, pyRepr) - (total - budget), pyRepr),
    };
  }
  return kept;
}
