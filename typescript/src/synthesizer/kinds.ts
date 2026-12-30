import { z, type ZodType } from "zod";
import { ConversationalGolden, Golden } from "@/dataset/golden";
import type { SourcedContext } from "@/synthesizer/chunking/contexts";
import {
  inputEvolutions,
  scenarioEvolutions,
} from "@/synthesizer/templates/evolution";
import {
  scratchInputEvolutions,
  scratchScenarioEvolutions,
} from "@/synthesizer/templates/evolution-from-scratch";
import * as generation from "@/synthesizer/templates/generation";
import * as quality from "@/synthesizer/templates/quality";
import * as scratch from "@/synthesizer/templates/scratch";
import * as styling from "@/synthesizer/templates/styling";
import type {
  ConversationalStylingConfig,
  StylingConfig,
} from "@/synthesizer/types";

/** Asks the synthesizer's model. */
export type Ask = <T>(prompt: string, schema: ZodType<T>) => Promise<T>;

/** An input or a scenario, before it's a golden. */
export interface Draft {
  text: string;
  /** The documents the model says it's based on. */
  usedSourceFiles: string[];
}

export interface DraftOptions {
  /** The chunks, labeled when they're from several documents. */
  context: string[];
  maxGoldens: number;
  /** Set when the context's documents were given as a list. */
  availableSourceFiles?: string[];
  targetFilesPerContext?: number;
}

export interface FinishedDraft extends Draft {
  evolutions: string[];
  /** Unset when it was generated from scratch, like the ones below. */
  quality?: number;
  context?: SourcedContext;
  expected?: string;
}

/** What differs between generating single-turn and multi-turn goldens. */
export interface GoldenKind<G> {
  /** Drafts of what to ask, from a context or from nothing. */
  draft(ask: Ask, options: DraftOptions): Promise<Draft[]>;
  draftFromScratch(ask: Ask, count: number): Promise<Draft[]>;
  /** Which settings generating from scratch still needs. */
  missingForScratch(): string | undefined;
  /** Asks for a `score` and `feedback`. */
  qualityPrompt(text: string): string;
  rewrite(
    ask: Ask,
    context: string[],
    text: string,
    feedback: string,
  ): Promise<string>;
  evolutions: typeof inputEvolutions;
  scratchEvolutions: typeof scratchInputEvolutions;
  /** Set when there's a style to bring an evolved draft back to. */
  restyle?: (ask: Ask, text: string) => Promise<string>;
  /** Asks for the expected output or outcome, as text. */
  expectedPrompt(text: string, context: string): string;
  toGolden(draft: FinishedDraft): G;
}

const usedSourceFiles = z.array(z.string()).nullish();
const inputsSchema = z.object({
  data: z.array(
    z.object({ input: z.string(), used_source_files: usedSourceFiles }),
  ),
});
const scenariosSchema = z.object({
  data: z.array(
    z.object({ scenario: z.string(), used_source_files: usedSourceFiles }),
  ),
});

const isUnset = (value: unknown) => value === undefined || value === null;

/** The same in both SDKs, as it's stored with the golden. */
function metadataOf(
  { evolutions, quality, context, usedSourceFiles }: FinishedDraft,
  qualityKey: string,
): Record<string, unknown> {
  if (!context) return { evolutions };
  return {
    evolutions,
    [qualityKey]: quality,
    context_source_files: [...context.sourceFiles],
    used_source_files: usedSourceFiles,
    ...(context.quality !== undefined && { context_quality: context.quality }),
  };
}

const severalFiles = (context?: SourcedContext): string[] | undefined =>
  context && context.sourceFiles.length > 1
    ? [...context.sourceFiles]
    : undefined;

export function singleTurnKind(style: StylingConfig): GoldenKind<Golden> {
  const { scenario, task, inputFormat, expectedOutputFormat } = style;
  const toDrafts = ({ data }: z.infer<typeof inputsSchema>): Draft[] =>
    data.map(({ input, used_source_files }) => ({
      text: input,
      usedSourceFiles: used_source_files ?? [],
    }));
  return {
    draft: async (ask, { maxGoldens, ...options }) =>
      toDrafts(
        await ask(
          generation.generateSyntheticInputs({
            ...options,
            maxGoldensPerContext: maxGoldens,
            scenario,
            task,
            inputFormat,
          }),
          inputsSchema,
        ),
      ),
    draftFromScratch: async (ask, count) =>
      toDrafts(
        await ask(
          scratch.generateSyntheticPrompts({
            scenario: scenario!,
            task: task!,
            inputFormat: inputFormat!,
            numGoldens: count,
          }),
          inputsSchema,
        ),
      ),
    missingForScratch: () =>
      [scenario, task, inputFormat].some(isUnset)
        ? "`scenario`, `task` and `inputFormat` in `stylingConfig`"
        : undefined,
    qualityPrompt: quality.evaluateSyntheticInputs,
    rewrite: async (ask, context, originalQuery, feedback) =>
      (
        await ask(
          generation.rewriteSyntheticInputs({
            context,
            originalQuery,
            feedback,
          }),
          z.object({ rewritten_input: z.string() }),
        )
      ).rewritten_input,
    evolutions: inputEvolutions,
    scratchEvolutions: scratchInputEvolutions,
    restyle:
      scenario || task || inputFormat
        ? async (ask, evolvedInput) =>
            (
              await ask(
                generation.rewriteEvolvedInput({
                  evolvedInput,
                  scenario,
                  task,
                  inputFormat,
                }),
                z.object({ input: z.string() }),
              )
            ).input
        : undefined,
    expectedPrompt: (input, context) =>
      generation.generateSyntheticExpectedOutput({
        input,
        context,
        expectedOutputFormat,
      }),
    toGolden: (draft) =>
      new Golden({
        input: draft.text,
        // A copy, as several goldens are made from one context.
        context: draft.context && [...draft.context.chunks],
        expectedOutput: draft.expected,
        sourceFile: draft.context?.sourceFiles[0],
        sourceFiles: severalFiles(draft.context),
        additionalMetadata: metadataOf(draft, "synthetic_input_quality"),
      }),
  };
}

export function multiTurnKind(
  style: ConversationalStylingConfig,
): GoldenKind<ConversationalGolden> {
  const {
    scenarioContext,
    conversationalTask,
    participantRoles,
    scenarioFormat,
    expectedOutcomeFormat,
  } = style;
  const toDrafts = ({ data }: z.infer<typeof scenariosSchema>): Draft[] =>
    data.map(({ scenario, used_source_files }) => ({
      text: scenario,
      usedSourceFiles: used_source_files ?? [],
    }));
  return {
    draft: async (ask, { maxGoldens, ...options }) =>
      toDrafts(
        await ask(
          generation.generateSyntheticScenarios({
            ...options,
            maxGoldensPerContext: maxGoldens,
            scenarioContext,
            conversationalTask,
            participantRoles,
            scenarioFormat,
          }),
          scenariosSchema,
        ),
      ),
    draftFromScratch: async (ask, count) =>
      toDrafts(
        await ask(
          scratch.generateSyntheticConversationalScenarios({
            scenario: scenarioContext!,
            conversationalTask: conversationalTask!,
            participantRoles: participantRoles!,
            scenarioFormat,
            numGoldens: count,
          }),
          scenariosSchema,
        ),
      ),
    missingForScratch: () =>
      [scenarioContext, conversationalTask, participantRoles].some(isUnset)
        ? "`scenarioContext`, `conversationalTask` and `participantRoles` in `conversationalStylingConfig`"
        : undefined,
    qualityPrompt: quality.evaluateSyntheticScenarios,
    rewrite: async (ask, context, originalScenario, feedback) =>
      (
        await ask(
          generation.rewriteSyntheticScenarios({
            context,
            originalScenario,
            feedback,
          }),
          z.object({ rewritten_scenario: z.string() }),
        )
      ).rewritten_scenario,
    evolutions: scenarioEvolutions,
    scratchEvolutions: scratchScenarioEvolutions,
    restyle:
      scenarioContext ||
      conversationalTask ||
      participantRoles ||
      scenarioFormat
        ? async (ask, evolvedScenario) =>
            (
              await ask(
                generation.rewriteEvolvedScenario({
                  evolvedScenario,
                  scenarioContext,
                  conversationalTask,
                  participantRoles,
                  scenarioFormat,
                }),
                z.object({ scenario: z.string() }),
              )
            ).scenario
        : undefined,
    expectedPrompt: (scenario, context) =>
      generation.generateSyntheticExpectedOutcomeConversational({
        scenario,
        context,
        expectedOutcomeFormat,
      }),
    toGolden: (draft) =>
      new ConversationalGolden({
        scenario: draft.text,
        context: draft.context && [...draft.context.chunks],
        expectedOutcome: draft.expected,
        sourceFiles: severalFiles(draft.context),
        additionalMetadata: {
          ...metadataOf(draft, "synthetic_scenario_quality"),
          ...(draft.context && {
            source_files: draft.context.sourceFiles[0],
          }),
        },
      }),
  };
}

/** The style existing goldens share, as the model sees it. */
export async function inferStyling(
  ask: Ask,
  inputs: string[],
): Promise<StylingConfig> {
  const { scenario, task, input_format } = await ask(
    styling.extractPromptStructureFromInputs(inputs),
    z.object({
      scenario: z.string(),
      task: z.string(),
      input_format: z.string(),
    }),
  );
  return { scenario, task, inputFormat: input_format };
}

export async function inferConversationalStyling(
  ask: Ask,
  scenarios: string[],
): Promise<ConversationalStylingConfig> {
  const { scenario_context, conversational_task, participant_roles } =
    await ask(
      styling.extractConversationalStructureFromScenarios(scenarios),
      z.object({
        scenario_context: z.string(),
        conversational_task: z.string(),
        participant_roles: z.string(),
      }),
    );
  return {
    scenarioContext: scenario_context,
    conversationalTask: conversational_task,
    participantRoles: participant_roles,
  };
}
