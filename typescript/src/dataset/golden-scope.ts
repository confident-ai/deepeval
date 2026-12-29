import { AsyncLocalStorage } from "node:async_hooks";
import type { ConversationalGolden, Golden } from "@/dataset/golden";

/** One turn of an `evalsIterator()` loop. */
export interface GoldenScope {
  /** Set once the iterator has picked the turn's golden. */
  index?: number;
  golden?: Golden | ConversationalGolden;
  iterator: object;
}

export type EnterGolden = (
  index: number,
  golden: Golden | ConversationalGolden,
) => void;

const storage = new AsyncLocalStorage<GoldenScope>();

/** The golden of the `evalsIterator()` turn this is called in, if any. */
export const getCurrentGolden = (): Golden | ConversationalGolden | undefined =>
  storage.getStore()?.golden;

export function currentGoldenScope(): GoldenScope | undefined {
  return storage.getStore();
}

/**
 * Give each turn of the loop its own scope, which everything the loop body
 * starts inherits, however long it runs. That's how traces from agent calls
 * that overlap are told apart.
 *
 * `enterWith` has to run synchronously in the caller's `next()`: after an
 * `await`, a generator's context is no longer the one the loop body resumes in.
 */
export function scopeEachTurn<T>(
  create: (enter: EnterGolden, id: object) => AsyncGenerator<T>,
): AsyncGenerator<T> {
  const id = {};
  let scope: GoldenScope = { iterator: id };
  const generator = create((index, golden) => {
    scope.index = index;
    scope.golden = golden;
  }, id);
  const next = generator.next.bind(generator);
  generator.next = (...args) => {
    scope = { iterator: id };
    storage.enterWith(scope);
    return next(...args);
  };
  return generator;
}
