/** `count` different items, in a random order. */
export function sample<T>(items: T[], count: number): T[] {
  const pool = [...items];
  for (let i = 0; i < Math.min(count, pool.length); i++) {
    const j = i + Math.floor(Math.random() * (pool.length - i));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, count);
}

/** One of the items, picked as often as its weight says. */
export function weightedChoice<T>(choices: [item: T, weight: number][]): T {
  const total = choices.reduce((sum, [, weight]) => sum + weight, 0);
  let remaining = Math.random() * total;
  for (const [item, weight] of choices) {
    remaining -= weight;
    if (remaining < 0) return item;
  }
  return choices[choices.length - 1][0];
}
