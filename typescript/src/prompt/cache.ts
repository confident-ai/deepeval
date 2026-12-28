// Saved copies of pulled prompts, and the background fetches that keep them
// fresh. The TS counterpart of the cache and polling in Python's
// `deepeval/prompt/prompt.py`.

import { randomUUID } from "crypto";
import * as fs from "fs";
import * as path from "path";
import { HIDDEN_DIR, PROMPT_CACHE_FILE } from "@/constants";
import { isReadOnlyFileSystem } from "@/config/utils";
import { getLogger } from "@/logger";
import type { PromptResponse } from "@/prompt/types";

const logger = getLogger("deepeval.prompt.cache");
const CACHE_VERSION = 1;
/** Node fires a longer `setTimeout` immediately. */
const MAX_TIMER_MS = 2 ** 31 - 1;

/** What a pull asked for. Each one is saved separately. */
export type PromptSelector =
  | { by: "label"; label: string }
  | { by: "version"; version: string }
  | { by: "commit"; hash: string; branch?: string }
  | { by: "latest"; branch: string };

export interface PromptCacheKey {
  /** The project, so switching API keys never returns another project's copy. */
  scope: string;
  alias: string;
  selector: PromptSelector;
}

interface SavedPrompt {
  fetchedAt: number;
  response: PromptResponse;
}

interface CacheFile {
  version: number;
  prompts: Record<string, SavedPrompt>;
}

// Also what makes caching work on a read-only filesystem. `null` marks a copy
// that was dropped, in case it couldn't be removed from the file.
const memory = new Map<string, SavedPrompt | null>();
/** Bumped on every drop, so a fetch already in flight can't undo it. */
const generations = new Map<string, number>();

function serializeKey({ scope, alias, selector }: PromptCacheKey): string {
  const target =
    selector.by === "label"
      ? [selector.label]
      : selector.by === "version"
        ? [selector.version]
        : selector.by === "commit"
          ? [selector.hash, selector.branch ?? null]
          : [selector.branch];
  return JSON.stringify([scope, alias, selector.by, ...target]);
}

function cachePath(): string {
  return path.join(process.cwd(), HIDDEN_DIR, PROMPT_CACHE_FILE);
}

function readFile(): CacheFile {
  if (!isReadOnlyFileSystem()) {
    try {
      const parsed = JSON.parse(
        fs.readFileSync(cachePath(), "utf-8"),
      ) as CacheFile;
      if (parsed.version === CACHE_VERSION && parsed.prompts) return parsed;
    } catch {
      // Missing or corrupted: start again.
    }
  }
  return { version: CACHE_VERSION, prompts: {} };
}

function updateFile(mutate: (prompts: CacheFile["prompts"]) => void): void {
  if (isReadOnlyFileSystem()) return;
  const file = cachePath();
  const temporary = `${file}.${process.pid}.${randomUUID()}.tmp`;
  try {
    const cache = readFile();
    mutate(cache.prompts);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    // Renamed into place, so another process never reads half a file.
    fs.writeFileSync(temporary, JSON.stringify(cache), "utf-8");
    fs.renameSync(temporary, file);
  } catch (error) {
    logger.debug(`Could not save the prompt cache: ${error}`);
    fs.rmSync(temporary, { force: true });
  }
}

/** A copy the caller can change without changing what's saved. */
export function readSavedPrompt(key: PromptCacheKey): SavedPrompt | undefined {
  const id = serializeKey(key);
  let saved = memory.get(id);
  if (saved === undefined) {
    saved = readFile().prompts[id];
    if (saved) memory.set(id, saved);
  }
  return saved ? structuredClone(saved) : undefined;
}

export function promptGeneration(key: PromptCacheKey): number {
  return generations.get(serializeKey(key)) ?? 0;
}

/** Returns false, saving nothing, if the copy was dropped since `generation`. */
export function savePrompt(
  key: PromptCacheKey,
  response: PromptResponse,
  generation: number,
): boolean {
  if (promptGeneration(key) !== generation) return false;
  const id = serializeKey(key);
  const saved = { fetchedAt: Date.now(), response: structuredClone(response) };
  memory.set(id, saved);
  updateFile((prompts) => {
    prompts[id] = saved;
  });
  return true;
}

/** Drop a copy that's known to be out of date, such as after a push. */
export function dropSavedPrompt(key: PromptCacheKey): void {
  const id = serializeKey(key);
  generations.set(id, promptGeneration(key) + 1);
  memory.set(id, null);
  updateFile((prompts) => {
    delete prompts[id];
  });
}

/** Drop every copy of a prompt, or only the ones pulled in one way. */
export function dropSavedPrompts(
  { scope, alias }: Omit<PromptCacheKey, "selector">,
  pulledBy?: PromptSelector["by"],
): void {
  const matches = (id: string) => {
    const [savedScope, savedAlias, by] = JSON.parse(id);
    return (
      savedScope === scope &&
      savedAlias === alias &&
      (!pulledBy || by === pulledBy)
    );
  };
  const saved = Object.keys(readFile().prompts).filter(matches);
  for (const id of new Set([...memory.keys()].filter(matches).concat(saved))) {
    generations.set(id, (generations.get(id) ?? 0) + 1);
    memory.set(id, null);
  }
  if (saved.length === 0) return;
  updateFile((prompts) => {
    for (const id of Object.keys(prompts).filter(matches)) delete prompts[id];
  });
}

// ==========================================
// Background refresh
// ==========================================

/** Something that wants each new copy, which is to say a `Prompt`. */
export interface PromptSubscriber {
  applyRefreshedPrompt(response: PromptResponse): void;
}

interface Subscription {
  subscriber: WeakRef<PromptSubscriber>;
  refreshMs: number;
}

/**
 * One per saved copy, however many `Prompt`s pulled it, so creating a `Prompt`
 * per request doesn't add a fetch per request. Holds its subscribers weakly,
 * and stops when the last one is gone.
 */
class Refresher {
  private readonly subscriptions = new Map<
    WeakRef<PromptSubscriber>,
    Subscription
  >();
  private timer: NodeJS.Timeout | undefined;
  private fetching = false;
  private lastAttempt = 0;

  constructor(
    private readonly key: PromptCacheKey,
    // Must not reference a `Prompt`, or that `Prompt` is never collected.
    private readonly fetchPrompt: () => Promise<PromptResponse>,
  ) {}

  subscribe(
    ref: WeakRef<PromptSubscriber>,
    refreshMs: number,
    fetchedAt: number,
  ): void {
    this.lastAttempt = Math.max(this.lastAttempt, fetchedAt);
    this.subscriptions.set(ref, { subscriber: ref, refreshMs });
    this.schedule();
  }

  unsubscribe(ref: WeakRef<PromptSubscriber>): void {
    this.subscriptions.delete(ref);
    this.schedule();
  }

  private schedule(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
    if (this.fetching) return;

    let refreshMs = Infinity;
    for (const [ref, subscription] of this.subscriptions) {
      if (ref.deref()) refreshMs = Math.min(refreshMs, subscription.refreshMs);
      else this.subscriptions.delete(ref);
    }
    if (this.subscriptions.size === 0) {
      refreshers.delete(serializeKey(this.key));
      return;
    }

    // Measured from the last fetch, so frequent pulls don't keep postponing it.
    const elapsed = Math.max(0, Date.now() - this.lastAttempt);
    const delay = Math.min(refreshMs - elapsed, MAX_TIMER_MS);
    if (delay <= 0) {
      // An old copy from an earlier process. Not left to a timer, which a
      // short script would exit before, and so never get a newer copy.
      void this.refresh();
      return;
    }
    this.timer = setTimeout(() => {
      // Woken early when the wait was longer than a timer can be.
      this.schedule();
    }, delay);
    this.timer.unref();
  }

  private async refresh(): Promise<void> {
    this.fetching = true;
    this.lastAttempt = Date.now();
    const generation = promptGeneration(this.key);
    try {
      const response = await this.fetchPrompt();
      if (savePrompt(this.key, response, generation)) {
        for (const ref of [...this.subscriptions.keys()]) {
          ref.deref()?.applyRefreshedPrompt(structuredClone(response));
        }
      }
    } catch (error) {
      logger.debug(`Could not refresh prompt '${this.key.alias}': ${error}`);
    } finally {
      this.fetching = false;
      this.schedule();
    }
  }
}

const refreshers = new Map<string, Refresher>();

/** Returns a function that stops it for this subscriber. */
export function keepPromptFresh(
  key: PromptCacheKey,
  subscriber: PromptSubscriber,
  options: {
    refreshSeconds: number;
    fetchedAt: number;
    fetchPrompt: () => Promise<PromptResponse>;
  },
): () => void {
  const id = serializeKey(key);
  let refresher = refreshers.get(id);
  if (!refresher) {
    refresher = new Refresher(key, options.fetchPrompt);
    refreshers.set(id, refresher);
  }
  const active = refresher;
  const ref = new WeakRef(subscriber);
  active.subscribe(ref, options.refreshSeconds * 1000, options.fetchedAt);
  return () => active.unsubscribe(ref);
}
