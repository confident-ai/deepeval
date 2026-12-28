import { z } from "zod";
import { getSettings } from "@/config/settings";
import { mapWithConcurrency } from "@/env-flags";
import { getLogger } from "@/logger";
import type { DeepEvalBaseEmbeddingModel, DeepEvalBaseLLM } from "@/models";
import { cosineSimilarity } from "@/models/embeddings";
import type { SourcedContext } from "@/synthesizer/chunking/contexts";
import {
  loadTokenizer,
  readDocument,
  splitIntoChunks,
} from "@/synthesizer/chunking/document";
import type { ModelCalls } from "@/synthesizer/model-calls";
import type { SynthesizerProgress } from "@/synthesizer/progress";
import { sample } from "@/synthesizer/random";
import { evaluateContext } from "@/synthesizer/templates/quality";
import type { ContextConstructionConfig } from "@/synthesizer/types";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";

const logger = getLogger("deepeval.synthesizer");

const DEFAULT_MAX_CONCURRENT_DOCUMENTS = 2;
/** OpenAI takes at most 300,000 tokens and 2,048 texts in a request. */
const MAX_TOKENS_PER_REQUEST = 200_000;
const MAX_TEXTS_PER_REQUEST = 2_048;

const chunkQualitySchema = z.object({
  clarity: z.number(),
  depth: z.number(),
  structure: z.number(),
  relevance: z.number(),
});

type Limits = Required<
  Pick<
    ContextConstructionConfig,
    | "maxContextsPerDocument"
    | "minContextsPerDocument"
    | "maxContextLength"
    | "minContextLength"
    | "chunkSize"
    | "chunkOverlap"
    | "contextQualityThreshold"
    | "contextSimilarityThreshold"
    | "maxRetries"
  >
>;

export interface ContextGeneratorOptions extends Limits {
  documentPaths: string[];
  encoding?: string;
  embedder: DeepEvalBaseEmbeddingModel;
  criticModel: DeepEvalBaseLLM;
  calls: ModelCalls;
  progress: SynthesizerProgress;
}

function validate(options: ContextGeneratorOptions): void {
  if (!(options.documentPaths?.length > 0))
    throw new Error("`documentPaths` is empty or missing.");
  for (const name of [
    "chunkSize",
    "maxContextsPerDocument",
    "maxContextLength",
    "maxRetries",
  ] as const)
    if (!(Number.isInteger(options[name]) && options[name] > 0))
      throw new Error(`\`${name}\` must be a positive whole number.`);
  const { chunkSize, chunkOverlap, contextSimilarityThreshold } = options;
  if (!(Number.isInteger(chunkOverlap) && chunkOverlap >= 0))
    throw new Error("`chunkOverlap` must be a whole number, 0 or more.");
  if (chunkOverlap > chunkSize - 1)
    throw new Error(
      `\`chunkOverlap\` must not exceed ${chunkSize - 1} (chunkSize - 1).`,
    );
  if (!(contextSimilarityThreshold >= 0 && contextSimilarityThreshold <= 1))
    throw new Error("`contextSimilarityThreshold` must be between 0 and 1.");
}

/** Groups of similar chunks from each document, built around its best ones. */
export async function generateContexts(
  options: ContextGeneratorOptions,
): Promise<SourcedContext[]> {
  validate(options);
  const { encoding, progress } = options;
  const documentPaths = [...new Set(options.documentPaths)];
  const maxDocuments = Math.max(
    1,
    getSettings().DEEPEVAL_MAX_CONCURRENT_DOC_PROCESSING ??
      DEFAULT_MAX_CONCURRENT_DOCUMENTS,
  );
  const tokenizer = await loadTokenizer();

  // A document that can't be read fails everything, before anything is spent.
  const loading = progress.start("📚 Loading documents", documentPaths.length);
  const documents = await mapWithConcurrency(
    documentPaths,
    maxDocuments,
    async (file) => {
      const sections = await readDocument(file, encoding);
      loading.advance();
      return { file, sections };
    },
  );

  const constructing = progress.start(
    "🚧 Constructing contexts",
    documents.length,
  );
  let totalChunks = 0;
  const errors: unknown[] = [];
  const contexts = await mapWithConcurrency(
    documents,
    maxDocuments,
    async ({ file, sections }) => {
      try {
        const chunks = splitIntoChunks(
          sections,
          tokenizer,
          options.chunkSize,
          options.chunkOverlap,
        );
        checkEnoughChunks(file, chunks.length, options);
        const found = await contextsOf(file, chunks, options);
        totalChunks += chunks.length;
        return found;
      } catch (error) {
        logger.error(`Document pipeline failed for ${file}`, error);
        errors.push(error);
        return [];
      } finally {
        constructing.advance();
      }
    },
  );

  const all = contexts.flat();
  if (all.length === 0 && errors.length > 0) throw errors[0];
  const usedChunks = new Set(all.flatMap(({ chunks }) => chunks));
  progress.log(
    "SUCCESS",
    "Context Construction",
    `Utilizing ${usedChunks.size} out of ${totalChunks} chunks.`,
  );
  const { contextQualityThreshold: threshold } = options;
  const poor = all.filter(({ quality = 1 }) => quality < threshold).length;
  if (poor > 0)
    progress.log(
      "WARNING",
      "Context quality",
      `${poor} context(s) scored below the \`contextQualityThreshold\` of ${threshold}, as their documents had nothing better.`,
    );
  return all;
}

async function contextsOf(
  file: string,
  chunks: string[],
  options: ContextGeneratorOptions,
): Promise<SourcedContext[]> {
  const size = Math.min(options.maxContextLength, chunks.length);
  const [vectors, best] = await Promise.all([
    size > 1 ? embedAll(chunks, options) : [],
    bestChunks(chunks, options),
  ]);
  return best.map(({ index, quality }) => {
    const context = [chunks[index]];
    if (size > 1) {
      const similar = vectors
        .map((vector, i) => ({
          i,
          similarity: likeness(vectors[index], vector),
        }))
        .filter(({ i }) => i !== index)
        .sort((a, b) => b.similarity - a.similarity)
        .slice(0, size - 1);
      for (const { i, similarity } of similar)
        if (
          similarity > options.contextSimilarityThreshold &&
          !context.includes(chunks[i])
        )
          context.push(chunks[i]);
    }
    return {
      chunks: context,
      sourceFiles: [file],
      chunkSourceFiles: context.map(() => file),
      quality,
    };
  });
}

/**
 * How Python measures it: 1 minus the squared distance Chroma gives, which for
 * vectors of length 1 is this. It's 0 at a cosine similarity of 0.5.
 */
const likeness = (a: number[], b: number[]) => 2 * cosineSimilarity(a, b) - 1;

async function embedAll(
  chunks: string[],
  { embedder, chunkSize }: ContextGeneratorOptions,
): Promise<number[][]> {
  const batchSize = Math.min(
    MAX_TEXTS_PER_REQUEST,
    Math.max(1, Math.floor(MAX_TOKENS_PER_REQUEST / chunkSize)),
  );
  const vectors: number[][] = [];
  for (let start = 0; start < chunks.length; start += batchSize) {
    const batch = chunks.slice(start, start + batchSize);
    vectors.push(
      ...(await withoutAutomaticTracing(() => embedder.embedTexts(batch))),
    );
  }
  return vectors;
}

/**
 * Score `maxRetries` random chunks for each context, and keep the best. With
 * fewer chunks than that, only as many as there are contexts.
 */
async function bestChunks(
  chunks: string[],
  options: ContextGeneratorOptions,
): Promise<{ index: number; quality: number }[]> {
  const { criticModel, calls, maxRetries } = options;
  // Nothing can be asked about a blank chunk.
  const indexes = chunks.flatMap((chunk, i) => (chunk.trim() ? [i] : []));
  const count = Math.min(options.maxContextsPerDocument, indexes.length);
  const candidates =
    indexes.length >= count * maxRetries ? count * maxRetries : count;
  const scored = await Promise.all(
    sample(indexes, candidates).map(async (index) => {
      const { clarity, depth, structure, relevance } = await calls.ask(
        criticModel,
        evaluateContext(chunks[index]),
        chunkQualitySchema,
      );
      return { index, quality: (clarity + depth + structure + relevance) / 4 };
    }),
  );
  return scored.sort((a, b) => b.quality - a.quality).slice(0, count);
}

function checkEnoughChunks(
  file: string,
  count: number,
  {
    minContextsPerDocument,
    minContextLength,
    chunkSize,
    chunkOverlap,
  }: ContextGeneratorOptions,
): void {
  if (count < minContextsPerDocument) {
    const lines = [
      `Impossible to generate ${minContextsPerDocument} contexts from a document with ${count} chunks.`,
    ];
    if (count > 0) {
      const smaller = Math.max(Math.floor(chunkSize / 2), chunkOverlap + 1);
      const suggestions = [
        `Adjust the \`minContextsPerDocument\` to no more than ${count}.`,
      ];
      if (smaller < chunkSize)
        suggestions.push(
          `Reduce the \`chunkSize\` (e.g., to ${smaller}) to generate more chunks.`,
        );
      if (chunkOverlap > 0)
        suggestions.push(
          "Reduce the `chunkOverlap` to potentially generate more chunks.",
        );
      lines.push(
        "You have the following options:",
        ...suggestions.map((suggestion, i) => `${i + 1}. ${suggestion}`),
      );
    }
    throw new Error(lines.join("\n"));
  }
  if (count < minContextLength)
    throw new Error(
      `${file} has ${count} chunks, which is less than the minimum context size of ${minContextLength}\n` +
        `Adjust the \`minContextLength\` to no more than ${count}, or reduce \`chunkSize\`.`,
    );
}
