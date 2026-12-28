import { pyRepr } from "@/templates/resolver";
import { RetrievedContextData, ToolCall } from "@/test-case";

/** A test case's field as Python writes it in a prompt. */
export function formatValue(value: unknown): string {
  return typeof value === "string" ? value : pyRepr(readable(value));
}

/** Prints as `text`, without quotes, inside a list as well. */
class Shown {
  constructor(private readonly text: string) {}
  toString() {
    return this.text;
  }
}

function readable(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(readable);
  if (value instanceof ToolCall) return new Shown(describeToolCall(value));
  return value instanceof RetrievedContextData ? String(value) : value;
}

export function describeToolCall(tool: ToolCall): string {
  const nested = (name: string, value: unknown) =>
    `${name}=${JSON.stringify(value, null, 4).split("\n").join("\n    ")}`;
  const { output, inputParameters } = tool;
  const isObject =
    output !== null && typeof output === "object" && !Array.isArray(output);
  const fields = [
    tool.name && `name="${tool.name}"`,
    tool.type && `type="${tool.type}"`,
    tool.description && `description="${tool.description}"`,
    tool.reasoning && `reasoning="${tool.reasoning}"`,
    tool.turn != null && `turn=${tool.turn}`,
    inputParameters &&
      Object.keys(inputParameters).length > 0 &&
      nested("input_parameters", inputParameters),
    isObject && nested("output", output),
    output != null && !isObject && `output=${pyRepr(output)}`,
  ].filter(Boolean);
  return `ToolCall(\n    ${fields.join(",\n    ")}\n)`;
}
