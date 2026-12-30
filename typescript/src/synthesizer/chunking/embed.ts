import type { DeepEvalBaseEmbeddingModel } from "@/models";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";

/** OpenAI takes at most 300,000 tokens and 2,048 texts in a request. */
const MAX_TOKENS_PER_REQUEST = 200_000;
const MAX_TEXTS_PER_REQUEST = 2_048;

/** One vector for each chunk, in as many requests as that takes. */
export async function embedChunks(
  chunks: string[],
  embedder: DeepEvalBaseEmbeddingModel,
  chunkSize: number,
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
