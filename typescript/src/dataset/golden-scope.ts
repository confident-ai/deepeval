import { AsyncLocalStorage } from "node:async_hooks";

/** One turn of an `evalsIterator()` loop. */
export interface GoldenScope {
  /** Set once the iterator has picked the turn's golden. */
  index?: number;
  iterator: object;
}

const storage = new AsyncLocalStorage<GoldenScope>();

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
  create: (enter: (index: number) => void, id: object) => AsyncGenerator<T>,
): AsyncGenerator<T> {
  const id = {};
  let scope: GoldenScope = { iterator: id };
  const generator = create((index) => {
    scope.index = index;
  }, id);
  const next = generator.next.bind(generator);
  generator.next = (...args) => {
    scope = { iterator: id };
    storage.enterWith(scope);
    return next(...args);
  };
  return generator;
}
