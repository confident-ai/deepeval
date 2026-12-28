export type JsonObject = Record<string, any>;

/** A copy with only what JSON holds, under the names Python gives them. */
export function jsonable(value: unknown): any {
  if (value === undefined) return undefined;
  const snake = (key: string) =>
    key.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`);
  const rename = (item: any): any => {
    if (Array.isArray(item)) return item.map(rename);
    if (item === null || typeof item !== "object") return item;
    // The names in a plain object are the user's own.
    const isOurs = ![Object.prototype, null].includes(
      Object.getPrototypeOf(item),
    );
    if (!isOurs || typeof item.toJSON === "function") return item;
    return Object.fromEntries(
      Object.entries(item)
        .filter(([, field]) => field != null)
        .map(([key, field]) => [snake(key), rename(field)]),
    );
  };
  try {
    return JSON.parse(JSON.stringify(rename(value)));
  } catch {
    // Circular, or with a BigInt in it.
    return String(value);
  }
}

export const serialize = (value: unknown): string =>
  JSON.stringify(value) ?? "null";
