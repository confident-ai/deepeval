import type { DeepEvalBaseEmbeddingModel, DeepEvalBaseLLM } from "@/models";

/** The ways to make a generated input or scenario more complex. */
export enum Evolution {
  REASONING = "Reasoning",
  /** Left out when generating from scratch, as there's no context. */
  MULTICONTEXT = "Multi-context",
  CONCRETIZING = "Concretizing",
  CONSTRAINED = "Constrained",
  COMPARATIVE = "Comparative",
  HYPOTHETICAL = "Hypothetical",
  /** Moves to a rarer topic, which the context may not cover. */
  IN_BREADTH = "In-Breadth",
}

/** How good a generated input or scenario has to be. */
export interface FiltrationConfig {
  /** Scores each one. Defaults to the synthesizer's model. */
  criticModel?: DeepEvalBaseLLM | string;
  /** From 0 to 1. One that scores lower is rewritten. Defaults to 0.5. */
  syntheticInputQualityThreshold?: number;
  /** The most times each one is scored. Defaults to 3. */
  maxQualityRetries?: number;
}

export interface EvolutionConfig {
  /** How many times each input or scenario is evolved. Defaults to 1. */
  numEvolutions?: number;
  /** How likely each evolution is. Defaults to all of them, equally. */
  evolutions?: Partial<Record<Evolution, number>>;
}

/** What single-turn goldens should be like. */
export interface StylingConfig {
  /** Who writes the inputs, and why. */
  scenario?: string;
  /** What your app does with them. */
  task?: string;
  inputFormat?: string;
  expectedOutputFormat?: string;
}

/** What multi-turn goldens should be like. */
export interface ConversationalStylingConfig {
  /** The setting the conversations happen in. */
  scenarioContext?: string;
  /** What the conversations are meant to achieve. */
  conversationalTask?: string;
  participantRoles?: string;
  scenarioFormat?: string;
  expectedOutcomeFormat?: string;
}

/** How contexts are made from documents. */
export interface ContextConstructionConfig {
  /** Defaults to the model the CLI set, or OpenAI's `text-embedding-3-small`. */
  embedder?: DeepEvalBaseEmbeddingModel | string;
  /** Scores each chunk. Defaults to the synthesizer's model. */
  criticModel?: DeepEvalBaseLLM | string;
  /** Of text and Markdown files. Detected when it's left out. */
  encoding?: string;
  /** Defaults to 3. */
  maxContextsPerDocument?: number;
  /** A document with fewer chunks than this is skipped. Defaults to 1. */
  minContextsPerDocument?: number;
  /** The most chunks in a context. Defaults to 3. */
  maxContextLength?: number;
  /** A document with fewer chunks than this is skipped. Defaults to 1. */
  minContextLength?: number;
  /** In tokens. Defaults to 1024. */
  chunkSize?: number;
  /** In tokens. Defaults to 0. */
  chunkOverlap?: number;
  /**
   * From 0 to 1. The chunks that score highest are used either way, with a
   * warning about the ones below this. Defaults to 0.5.
   */
  contextQualityThreshold?: number;
  /** From 0 to 1: how alike the chunks of a context are. Defaults to 0. */
  contextSimilarityThreshold?: number;
  /** How many chunks to score for each context. Defaults to 3. */
  maxRetries?: number;
  /** Merge similar contexts of different documents. Defaults to false. */
  allowCrossFileContexts?: boolean;
  /** How many documents to merge, at least 2. Defaults to a random number. */
  targetFilesPerContext?: number;
  /** The most documents to merge, at least 2. Defaults to 3. */
  maxFilesPerContext?: number;
}
