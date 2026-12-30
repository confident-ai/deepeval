import type { DeepEvalBaseEmbeddingModel } from "@/models";
import { cosineSimilarity } from "@/models/embeddings";
import { embedChunks } from "@/synthesizer/chunking/embed";
import { sample } from "@/synthesizer/random";

/** A context, and the documents it came from. */
export interface SourcedContext {
  chunks: string[];
  /** Without repeats. Empty when they aren't known. */
  sourceFiles: string[];
  /** The document of each chunk. */
  chunkSourceFiles: string[];
  /** From 0 to 1: how good the chunk it was built around is. */
  quality?: number;
}

/** Say which document each chunk is from, once there's more than one. */
export function labelChunks({
  chunks,
  chunkSourceFiles,
}: Pick<SourcedContext, "chunks" | "chunkSourceFiles">): string[] {
  if (
    chunkSourceFiles.length !== chunks.length ||
    new Set(chunkSourceFiles).size < 2
  )
    return chunks;
  return chunks.map((chunk, i) => `[SOURCE: ${chunkSourceFiles[i]}] ${chunk}`);
}

export interface MergeOptions {
  targetFilesPerContext?: number;
  maxFilesPerContext: number;
}

export function validateMergeOptions({
  targetFilesPerContext,
  maxFilesPerContext,
}: MergeOptions): void {
  if (targetFilesPerContext !== undefined && targetFilesPerContext < 2)
    throw new Error(
      "`targetFilesPerContext` must be at least 2 when provided.",
    );
  if (maxFilesPerContext < 2)
    throw new Error("`maxFilesPerContext` must be at least 2.");
}

/**
 * What each context is about, as the average of its chunks. They can be too long
 * to embed when joined.
 */
async function embedContexts(
  contexts: SourcedContext[],
  embedder: DeepEvalBaseEmbeddingModel,
  chunkSize: number,
): Promise<number[][]> {
  const chunks = [...new Set(contexts.flatMap((context) => context.chunks))];
  const vectors = await embedChunks(chunks, embedder, chunkSize);
  const vectorOf = new Map(chunks.map((chunk, i) => [chunk, vectors[i]]));
  return contexts.map((context) => {
    const own = context.chunks.map((chunk) => vectorOf.get(chunk)!);
    return own[0].map(
      (_, i) => own.reduce((sum, vector) => sum + vector[i], 0) / own.length,
    );
  });
}

/**
 * Merge each context with the ones most like it from other documents. Each is
 * used once, so nothing is repeated across goldens.
 */
export async function mergeAcrossFiles(
  contexts: SourcedContext[],
  embedder: DeepEvalBaseEmbeddingModel,
  options: MergeOptions,
  chunkSize = 1024,
): Promise<{ contexts: SourcedContext[]; underfilled: number }> {
  validateMergeOptions(options);
  const { targetFilesPerContext, maxFilesPerContext } = options;
  const files = new Set(contexts.flatMap(({ sourceFiles }) => sourceFiles));
  if (files.size < 2) return { contexts, underfilled: 0 };

  const embeddings = await embedContexts(contexts, embedder, chunkSize);
  const most = Math.min(files.size, maxFilesPerContext);
  const merged: SourcedContext[] = [];
  const used = new Set<number>();
  let underfilled = 0;

  for (const [index, context] of contexts.entries()) {
    if (used.has(index)) continue;
    used.add(index);
    if (context.sourceFiles.length === 0) {
      merged.push(context);
      continue;
    }
    const target =
      targetFilesPerContext === undefined
        ? 2 + Math.floor(Math.random() * (most - 1))
        : Math.min(targetFilesPerContext, most);

    const candidates = contexts
      .map((candidate, i) => ({ candidate, i }))
      .filter(
        ({ candidate, i }) => !used.has(i) && candidate.sourceFiles.length > 0,
      );
    // Shuffled first, so that ties are broken at random.
    const ranked = sample(candidates, candidates.length)
      .map((entry) => ({
        ...entry,
        similarity: cosineSimilarity(embeddings[index], embeddings[entry.i]),
      }))
      .sort((a, b) => b.similarity - a.similarity);

    const sources = new Set(context.sourceFiles);
    const group = [context];
    for (const { candidate, i } of ranked) {
      if (sources.size >= target) break;
      if (candidate.sourceFiles.some((file) => sources.has(file))) continue;
      used.add(i);
      group.push(candidate);
      for (const file of candidate.sourceFiles) sources.add(file);
    }
    if (targetFilesPerContext !== undefined && sources.size < target)
      underfilled++;
    merged.push({
      chunks: group.flatMap(({ chunks }) => chunks),
      sourceFiles: [...sources],
      chunkSourceFiles: group.flatMap((one) => one.chunkSourceFiles),
      quality: context.quality,
    });
  }
  return { contexts: merged, underfilled };
}
