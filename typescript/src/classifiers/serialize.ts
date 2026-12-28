import { inspect } from "node:util";
import { ToolCall } from "@/test-case";

export type JsonObject = Record<string, any>;

/** A copy with only what JSON holds, and tool calls named as in Python. */
export function jsonable(value: unknown): any {
  if (value === undefined) return undefined;
  const snake = (key: string) =>
    key.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);
  const rename = (item: any): any => {
    if (Array.isArray(item)) return item.map(rename);
    if (item === null || typeof item !== "object") return item;
    // Any other names are the user's own.
    if (!(item instanceof ToolCall)) return item;
    return Object.fromEntries(
      Object.entries(item)
        .filter(([, field]) => field != null)
        .map(([key, field]) => [snake(key), field]),
    );
  };
  try {
    const json = JSON.stringify(rename(value), (_key, field) =>
      typeof field === "bigint" ? String(field) : field,
    );
    return json === undefined ? null : JSON.parse(json);
  } catch {
    // Circular, which `inspect` can still show.
    return inspect(value, { depth: 4 });
  }
}

export const serialize = (value: unknown): string =>
  JSON.stringify(value) ?? "null";
