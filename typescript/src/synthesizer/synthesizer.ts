import { z } from "zod";
import type { ConversationalGolden, Golden } from "@/dataset/golden";
import { initializeModel } from "@/metrics/utils";
import type { DeepEvalBaseLLM } from "@/models";
import { initializeEmbeddingModel } from "@/models/embeddings";
import { generateContexts } from "@/synthesizer/chunking/context-generator";
import {
  labelChunks,
  mergeAcrossFiles,
  validateMergeOptions,
  type SourcedContext,
} from "@/synthesizer/chunking/contexts";
import {
  inferConversationalStyling,
  inferStyling,
  multiTurnKind,
  singleTurnKind,
  type Ask,
  type Draft,
  type GoldenKind,
} from "@/synthesizer/kinds";
import { ModelCalls, scoreSchema } from "@/synthesizer/model-calls";
import { SynthesizerProgress } from "@/synthesizer/progress";
import { sample, weightedChoice } from "@/synthesizer/random";
import { saveGoldens, type SaveGoldensOptions } from "@/synthesizer/save";
import {
  Evolution,
  type ContextConstructionConfig,
  type ConversationalStylingConfig,
  type EvolutionConfig,
  type FiltrationConfig,
  type StylingConfig,
} from "@/synthesizer/types";
import { captureSynthesizerRun } from "@/telemetry";

const DEFAULT_MAX_CONCURRENT = 100;
const DEFAULT_MAX_GOLDENS = 2;
/** How many goldens to infer a style from. */
const MAX_STYLE_EXAMPLES = 10;

const feedbackSchema = z.object({
  score: scoreSchema,
  feedback: z.string().nullish(),
});

export interface SynthesizerOptions {
  /** Generates the goldens. Defaults to the model metrics use. */
  model?: DeepEvalBaseLLM | string;
  /** The most calls to a model at once. Defaults to 100. */
  maxConcurrent?: number;
  filtrationConfig?: FiltrationConfig;
  evolutionConfig?: EvolutionConfig;
  /** For single-turn goldens. */
  stylingConfig?: StylingConfig;
  /** For multi-turn goldens. */
  conversationalStylingConfig?: ConversationalStylingConfig;
  /** Print what each generation cost. Defaults to false. */
  costTracking?: boolean;
}

interface FromDocsOptions {
  /** `.txt`, `.md`, `.markdown`, `.mdx`, `.pdf` or `.docx` files. */
  documentPaths: string[];
  /** Defaults to 2. */
  maxGoldensPerContext?: number;
  contextConstructionConfig?: ContextConstructionConfig;
}

interface FromContextsOptions {
  /** Each one is a list of texts about the same thing. */
  contexts: string[][];
  /** Defaults to 2. */
  maxGoldensPerContext?: number;
  /** The document, or documents, each context is from. */
  sourceFiles?: (string | string[] | undefined)[];
  /** The document each text of each context is from. */
  contextChunkSourceFiles?: string[][];
  /** How many of a context's documents each golden should draw on. */
  targetFilesPerContext?: number;
}

interface FromGoldensOptions<G> {
  goldens: G[];
  /** Defaults to 2. */
  maxGoldensPerGolden?: number;
}

interface ExpectedOutput {
  /** Also generate an `expectedOutput`. Defaults to true. */
  includeExpectedOutput?: boolean;
}

interface ExpectedOutcome {
  /** Also generate an `expectedOutcome`. Defaults to true. */
  includeExpectedOutcome?: boolean;
}

export type GenerateGoldensFromDocsOptions = FromDocsOptions & ExpectedOutput;
export type GenerateConversationalGoldensFromDocsOptions = FromDocsOptions &
  ExpectedOutcome;
export type GenerateGoldensFromContextsOptions = FromContextsOptions &
  ExpectedOutput;
export type GenerateConversationalGoldensFromContextsOptions =
  FromContextsOptions & ExpectedOutcome;
export type GenerateGoldensFromGoldensOptions = FromGoldensOptions<Golden> &
  ExpectedOutput;
export type GenerateConversationalGoldensFromGoldensOptions =
  FromGoldensOptions<ConversationalGolden> & ExpectedOutcome;

export interface GenerateGoldensFromScratchOptions {
  numGoldens: number;
}

/** One call to a `generate` method. */
interface Run<G> {
  calls: ModelCalls;
  /** Each golden as it's finished, so that a later failure doesn't lose it. */
  keep: (golden: G) => G;
  progress: SynthesizerProgress;
  ask: Ask;
}

/** What a context gives to generate from, however it was made. */
interface GenerationContext {
  context: SourcedContext;
  /** The documents to tell the model about. */
  availableSourceFiles?: string[];
}

const assertCount = (name: string, value: number) => {
  if (!(Number.isInteger(value) && value > 0))
    throw new Error(`\`${name}\` must be a positive whole number.`);
};

/** Generates goldens from documents, contexts, other goldens or nothing. */
export class Synthesizer {
  readonly model: DeepEvalBaseLLM;
  /**
   * The single-turn goldens of the last generation. When it failed, the ones it
   * had finished.
   */
  syntheticGoldens: Golden[] = [];
  /** The same for multi-turn goldens. */
  syntheticConversationalGoldens: ConversationalGolden[] = [];
  /** What the last generation cost in USD, when the model's prices are known. */
  synthesisCost?: number;

  private readonly options: SynthesizerOptions;
  private readonly criticModel: DeepEvalBaseLLM;
  private readonly numEvolutions: number;
  private readonly evolutions: [Evolution, number][];
  private lastWasMultiTurn = false;

  constructor(options: SynthesizerOptions = {}) {
    const { filtrationConfig = {}, evolutionConfig = {} } = options;
    this.options = options;
    if (options.maxConcurrent !== undefined)
      assertCount("maxConcurrent", options.maxConcurrent);
    this.model = initializeModel(options.model).model;
    this.criticModel = this.criticOr(filtrationConfig.criticModel);
    this.numEvolutions = evolutionConfig.numEvolutions ?? 1;
    const weights =
      evolutionConfig.evolutions ??
      Object.fromEntries(Object.values(Evolution).map((one) => [one, 1]));
    this.evolutions = Object.entries(weights) as [Evolution, number][];
    for (const [evolution, weight] of this.evolutions) {
      if (!Object.values(Evolution).includes(evolution))
        throw new Error(`Unknown evolution: '${evolution}'.`);
      if (!(weight >= 0))
        throw new Error(`The weight of '${evolution}' must be 0 or more.`);
    }
    if (!(Number.isInteger(this.numEvolutions) && this.numEvolutions >= 0))
      throw new Error("`numEvolutions` must be a whole number, 0 or more.");
    this.usableEvolutions(true);
  }

  // ==========================================
  // Single-turn goldens
  // ==========================================

  async generateGoldensFromDocs({
    includeExpectedOutput = true,
    ...options
  }: GenerateGoldensFromDocsOptions): Promise<Golden[]> {
    const kind = singleTurnKind(this.options.stylingConfig ?? {});
    return this.keepSingleTurn((run) =>
      this.fromDocs(run, kind, options, includeExpectedOutput),
    );
  }

  async generateGoldensFromContexts({
    includeExpectedOutput = true,
    ...options
  }: GenerateGoldensFromContextsOptions): Promise<Golden[]> {
    const kind = singleTurnKind(this.options.stylingConfig ?? {});
    return this.keepSingleTurn((run) =>
      this.fromContexts(run, kind, options, includeExpectedOutput),
    );
  }

  /** Needs `scenario`, `task` and `inputFormat` in `stylingConfig`. */
  async generateGoldensFromScratch({
    numGoldens,
  }: GenerateGoldensFromScratchOptions): Promise<Golden[]> {
    const kind = singleTurnKind(this.options.stylingConfig ?? {});
    return this.keepSingleTurn((run) =>
      this.fromScratch(run, kind, numGoldens),
    );
  }

  /** More like these, in their style unless there's a `stylingConfig`. */
  async generateGoldensFromGoldens({
    goldens,
    maxGoldensPerGolden = DEFAULT_MAX_GOLDENS,
    includeExpectedOutput = true,
  }: GenerateGoldensFromGoldensOptions): Promise<Golden[]> {
    assertCount("maxGoldensPerGolden", maxGoldensPerGolden);
    return this.keepSingleTurn(async (run) => {
      const styling =
        this.options.stylingConfig ??
        (await inferStyling(
          run.ask,
          examplesOf(goldens, ({ input }) => input),
        ));
      return this.fromGoldens(
        run,
        singleTurnKind(styling),
        goldens,
        maxGoldensPerGolden,
        includeExpectedOutput,
      );
    });
  }

  // ==========================================
  // Multi-turn goldens
  // ==========================================

  async generateConversationalGoldensFromDocs({
    includeExpectedOutcome = true,
    ...options
  }: GenerateConversationalGoldensFromDocsOptions): Promise<
    ConversationalGolden[]
  > {
    const kind = multiTurnKind(this.options.conversationalStylingConfig ?? {});
    return this.keepMultiTurn((run) =>
      this.fromDocs(run, kind, options, includeExpectedOutcome),
    );
  }

  async generateConversationalGoldensFromContexts({
    includeExpectedOutcome = true,
    ...options
  }: GenerateConversationalGoldensFromContextsOptions): Promise<
    ConversationalGolden[]
  > {
    const kind = multiTurnKind(this.options.conversationalStylingConfig ?? {});
    return this.keepMultiTurn((run) =>
      this.fromContexts(run, kind, options, includeExpectedOutcome),
    );
  }

  /**
   * Needs `scenarioContext`, `conversationalTask` and `participantRoles` in
   * `conversationalStylingConfig`.
   */
  async generateConversationalGoldensFromScratch({
    numGoldens,
  }: GenerateGoldensFromScratchOptions): Promise<ConversationalGolden[]> {
    const kind = multiTurnKind(this.options.conversationalStylingConfig ?? {});
    return this.keepMultiTurn((run) => this.fromScratch(run, kind, numGoldens));
  }

  /**
   * More like these, in their style unless there's a
   * `conversationalStylingConfig`.
   */
  async generateConversationalGoldensFromGoldens({
    goldens,
    maxGoldensPerGolden = DEFAULT_MAX_GOLDENS,
    includeExpectedOutcome = true,
  }: GenerateConversationalGoldensFromGoldensOptions): Promise<
    ConversationalGolden[]
  > {
    assertCount("maxGoldensPerGolden", maxGoldensPerGolden);
    return this.keepMultiTurn(async (run) => {
      const styling =
        this.options.conversationalStylingConfig ??
        (await inferConversationalStyling(
          run.ask,
          examplesOf(goldens, ({ scenario }) => scenario),
        ));
      return this.fromGoldens(
        run,
        multiTurnKind(styling),
        goldens,
        maxGoldensPerGolden,
        includeExpectedOutcome,
      );
    });
  }

  /** Save the goldens of the last generation. Returns the path written. */
  async saveAs(options: SaveGoldensOptions): Promise<string> {
    return saveGoldens(
      this.lastWasMultiTurn
        ? this.syntheticConversationalGoldens
        : this.syntheticGoldens,
      options,
    );
  }

  // ==========================================
  // Where goldens come from
  // ==========================================

  private async fromDocs<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    options: FromDocsOptions,
    includeExpected: boolean,
  ): Promise<G[]> {
    const config = options.contextConstructionConfig ?? {};
    const maxGoldens = options.maxGoldensPerContext ?? DEFAULT_MAX_GOLDENS;
    const maxContextsPerDocument = config.maxContextsPerDocument ?? 3;
    assertCount("maxGoldensPerContext", maxGoldens);
    const { targetFilesPerContext } = config;
    const merge = {
      targetFilesPerContext,
      maxFilesPerContext: config.maxFilesPerContext ?? 3,
    };
    if (config.allowCrossFileContexts) validateMergeOptions(merge);
    const embedder = initializeEmbeddingModel(config.embedder);
    this.capture(
      "docs",
      (options.documentPaths?.length ?? 0) *
        maxContextsPerDocument *
        maxGoldens,
    );

    let contexts = await generateContexts({
      documentPaths: options.documentPaths,
      encoding: config.encoding,
      embedder,
      criticModel: this.criticOr(config.criticModel),
      maxContextsPerDocument,
      minContextsPerDocument: config.minContextsPerDocument ?? 1,
      maxContextLength: config.maxContextLength ?? 3,
      minContextLength: config.minContextLength ?? 1,
      chunkSize: config.chunkSize ?? 1024,
      chunkOverlap: config.chunkOverlap ?? 0,
      contextQualityThreshold: config.contextQualityThreshold ?? 0.5,
      contextSimilarityThreshold: config.contextSimilarityThreshold ?? 0,
      maxRetries: config.maxRetries ?? 3,
      calls: run.calls,
      progress: run.progress,
    });
    if (config.allowCrossFileContexts) {
      const merged = await mergeAcrossFiles(
        contexts,
        embedder,
        merge,
        config.chunkSize,
      );
      contexts = merged.contexts;
      if (merged.underfilled > 0)
        run.progress.log(
          "WARNING",
          "Cross-file context merging",
          `${merged.underfilled} context(s) could not reach the requested \`targetFilesPerContext\` of ${targetFilesPerContext} due to too few distinct source files; generated with fewer files.`,
        );
    }
    return this.fromEachContext(
      run,
      kind,
      contexts.map((context) => ({
        context,
        availableSourceFiles: context.sourceFiles,
      })),
      { maxGoldens, includeExpected, targetFilesPerContext },
    );
  }

  private async fromContexts<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    options: FromContextsOptions,
    includeExpected: boolean,
  ): Promise<G[]> {
    const { contexts, sourceFiles, contextChunkSourceFiles } = options;
    const maxGoldens = options.maxGoldensPerContext ?? DEFAULT_MAX_GOLDENS;
    assertCount("maxGoldensPerContext", maxGoldens);
    if (!contexts.every((chunks) => chunks.some((chunk) => chunk.trim())))
      throw new Error("Every one of the `contexts` needs some text.");
    this.capture("default", contexts.length * maxGoldens);

    return this.fromEachContext(
      run,
      kind,
      contexts.map((chunks, i) => {
        const files = sourceFiles?.[i];
        return {
          context: {
            chunks,
            sourceFiles: Array.isArray(files) ? files : files ? [files] : [],
            chunkSourceFiles: contextChunkSourceFiles?.[i] ?? [],
          },
          availableSourceFiles: Array.isArray(files) ? files : undefined,
        };
      }),
      {
        maxGoldens,
        includeExpected,
        targetFilesPerContext: options.targetFilesPerContext,
      },
    );
  }

  private async fromGoldens<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    goldens: {
      context?: string[];
      sourceFile?: string;
      additionalMetadata?: Record<string, any>;
    }[],
    maxGoldensPerGolden: number,
    includeExpected: boolean,
  ): Promise<G[]> {
    // One that's been through a CSV file has an empty list instead of none.
    const grounded = goldens.filter(({ context }) =>
      context?.some((chunk) => chunk.trim()),
    );
    if (grounded.length === 0)
      return this.fromScratch(run, kind, goldens.length * maxGoldensPerGolden);
    if (grounded.length < goldens.length)
      run.progress.log(
        "WARNING",
        "Goldens skipped",
        `${goldens.length - grounded.length} of the ${goldens.length} goldens have no \`context\`, so nothing is generated from them.`,
      );
    return this.fromContexts(
      run,
      kind,
      {
        contexts: grounded.map(({ context }) => context!),
        sourceFiles: grounded.map(
          ({ sourceFile, additionalMetadata }) =>
            // Where a multi-turn golden has it.
            sourceFile ?? additionalMetadata?.source_files,
        ),
        maxGoldensPerContext: maxGoldensPerGolden,
      },
      includeExpected,
    );
  }

  private async fromScratch<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    numGoldens: number,
  ): Promise<G[]> {
    const missing = kind.missingForScratch();
    if (missing)
      throw new TypeError(
        `${missing} must be set when generating goldens from scratch.`,
      );
    assertCount("numGoldens", numGoldens);
    this.usableEvolutions(false);
    this.capture("Scratch", numGoldens, Evolution.MULTICONTEXT);

    const step = run.progress.start(
      `✨ Generating up to ${numGoldens} goldens from scratch`,
      numGoldens,
    );
    const drafts = await kind.draftFromScratch(run.ask, numGoldens);
    return Promise.all(
      drafts.slice(0, numGoldens).map(async (draft) => {
        const evolved = await this.evolve(run, kind, draft.text);
        step.advance();
        return run.keep(kind.toGolden({ ...draft, ...evolved }));
      }),
    );
  }

  // ==========================================
  // The pipeline
  // ==========================================

  private async fromEachContext<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    contexts: GenerationContext[],
    options: {
      maxGoldens: number;
      includeExpected: boolean;
      targetFilesPerContext?: number;
    },
  ): Promise<G[]> {
    const { maxGoldens, includeExpected, targetFilesPerContext } = options;
    const step = run.progress.start(
      `✨ Generating up to ${contexts.length * maxGoldens} goldens`,
      contexts.length * maxGoldens,
    );
    const goldens = await Promise.all(
      contexts.map(async ({ context, availableSourceFiles }) => {
        const labeled = labelChunks(context);
        const drafts = (
          await kind.draft(run.ask, {
            context: labeled,
            maxGoldens,
            availableSourceFiles,
            // It can't draw on more than there are.
            targetFilesPerContext:
              targetFilesPerContext &&
              availableSourceFiles &&
              Math.min(targetFilesPerContext, availableSourceFiles.length),
          })
        ).slice(0, maxGoldens);
        // The model may have had less to ask.
        step.advance(maxGoldens - drafts.length);

        return Promise.all(
          drafts.map(async (draft) => {
            const filtered = await this.filter(run, kind, labeled, draft);
            const evolved = await this.evolve(
              run,
              kind,
              filtered.text,
              labeled,
            );
            const text = kind.restyle
              ? await kind.restyle(run.ask, evolved.text)
              : evolved.text;
            const expected = includeExpected
              ? await run.calls.write(
                  this.model,
                  kind.expectedPrompt(text, context.chunks.join("\n")),
                )
              : undefined;
            step.advance();
            return run.keep(
              kind.toGolden({
                text,
                usedSourceFiles: draft.usedSourceFiles,
                evolutions: evolved.evolutions,
                quality: filtered.quality,
                context,
                expected,
              }),
            );
          }),
        );
      }),
    );
    return goldens.flat();
  }

  /** Rewrite a draft until the critic finds it good enough. */
  private async filter<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    context: string[],
    draft: Draft,
  ): Promise<{ text: string; quality: number }> {
    const { syntheticInputQualityThreshold = 0.5, maxQualityRetries = 3 } =
      this.options.filtrationConfig ?? {};
    let { text } = draft;
    let quality = 0;
    for (let i = 0; i < maxQualityRetries; i++) {
      const { score, feedback } = await run.calls.ask(
        this.criticModel,
        kind.qualityPrompt(text),
        feedbackSchema,
      );
      quality = score;
      if (score >= syntheticInputQualityThreshold) break;
      text = await kind.rewrite(run.ask, context, text, feedback ?? "");
    }
    return { text, quality };
  }

  /** Throws when there are none, but some are needed. */
  private usableEvolutions(hasContext: boolean): [Evolution, number][] {
    const usable = this.evolutions.filter(
      ([evolution, weight]) =>
        weight > 0 && (hasContext || evolution !== Evolution.MULTICONTEXT),
    );
    if (usable.length === 0 && this.numEvolutions > 0)
      throw new Error(
        "`evolutions` in `evolutionConfig` has none that can be used here. Add one, or set `numEvolutions` to 0.",
      );
    return usable;
  }

  /** Make a draft more complex, in random ways. */
  private async evolve<G>(
    run: Run<G>,
    kind: GoldenKind<G>,
    text: string,
    context?: string[],
  ): Promise<{ text: string; evolutions: string[] }> {
    const evolutions: string[] = [];
    const choices = this.usableEvolutions(context !== undefined);
    for (let i = 0; i < this.numEvolutions; i++) {
      const evolution = weightedChoice(choices);
      const prompt =
        context || evolution === Evolution.MULTICONTEXT
          ? kind.evolutions[evolution](text, context ?? [])
          : kind.scratchEvolutions[evolution](text);
      text = await run.calls.write(this.model, prompt);
      evolutions.push(evolution);
    }
    return { text, evolutions };
  }

  // ==========================================
  // Each generation
  // ==========================================

  private async keepSingleTurn(
    generate: (run: Run<Golden>) => Promise<Golden[]>,
  ): Promise<Golden[]> {
    this.lastWasMultiTurn = false;
    const finished: Golden[] = [];
    this.syntheticGoldens = finished;
    const goldens = await this.run(generate, finished);
    this.syntheticGoldens = goldens;
    return goldens;
  }

  private async keepMultiTurn(
    generate: (
      run: Run<ConversationalGolden>,
    ) => Promise<ConversationalGolden[]>,
  ): Promise<ConversationalGolden[]> {
    this.lastWasMultiTurn = true;
    const finished: ConversationalGolden[] = [];
    this.syntheticConversationalGoldens = finished;
    const goldens = await this.run(generate, finished);
    this.syntheticConversationalGoldens = goldens;
    return goldens;
  }

  private async run<G>(
    generate: (run: Run<G>) => Promise<G[]>,
    finished: G[],
  ): Promise<G[]> {
    const calls = new ModelCalls(
      this.options.maxConcurrent ?? DEFAULT_MAX_CONCURRENT,
    );
    const progress = new SynthesizerProgress();
    try {
      const goldens = await generate({
        calls,
        progress,
        keep: (golden) => {
          finished.push(golden);
          return golden;
        },
        ask: (prompt, schema) => calls.ask(this.model, prompt, schema),
      });
      if (this.options.costTracking)
        progress.say(
          calls.cost === undefined
            ? "💰 API cost: unknown, as the model's prices aren't known"
            : `💰 API cost: ${calls.cost.toFixed(6)}`,
        );
      return goldens;
    } catch (error) {
      calls.abandon(error);
      throw error;
    } finally {
      this.synthesisCost = calls.cost;
      progress.stop();
    }
  }

  private criticOr(model?: DeepEvalBaseLLM | string): DeepEvalBaseLLM {
    return model === undefined ? this.model : initializeModel(model).model;
  }

  private capture(
    method: string,
    maxGenerations: number,
    without?: Evolution,
  ): void {
    captureSynthesizerRun({
      method,
      maxGenerations,
      numEvolutions: this.numEvolutions,
      evolutions: Object.fromEntries(
        this.evolutions.filter(([evolution]) => evolution !== without),
      ),
    });
  }
}

function examplesOf<G>(goldens: G[], textOf: (golden: G) => string): string[] {
  if (!(goldens?.length > 0)) throw new Error("`goldens` is empty or missing.");
  return sample(goldens, MAX_STYLE_EXAMPLES).map(textOf);
}
