import * as fs from "node:fs";
import * as path from "node:path";
import { Command, InvalidArgumentError } from "commander";
import { badParameter } from "@/cli/utils";
import {
  ConversationalGolden,
  EvaluationDataset,
  type Golden,
} from "@/dataset";
import { Synthesizer } from "@/synthesizer";
import { checkSaveOptions } from "@/synthesizer/save";

const METHODS = ["docs", "contexts", "scratch", "goldens"] as const;
const VARIATIONS = ["single-turn", "multi-turn"] as const;
const FILE_TYPES = ["json", "csv", "jsonl"] as const;

interface GenerateOptions {
  method: (typeof METHODS)[number];
  variation: (typeof VARIATIONS)[number];
  outputDir: string;
  fileType: (typeof FILE_TYPES)[number];
  fileName?: string;
  model?: string;
  syncMode?: boolean;
  maxConcurrent: number;
  includeExpected: boolean;
  costTracking?: boolean;
  documents?: string[];
  contextsFile?: string;
  goldensFile?: string;
  numGoldens?: number;
  maxGoldensPerContext: number;
  maxGoldensPerGolden: number;
  maxContextsPerDocument: number;
  minContextsPerDocument: number;
  chunkSize: number;
  chunkOverlap: number;
  contextQualityThreshold: number;
  contextSimilarityThreshold: number;
  maxRetries: number;
  scenario?: string;
  task?: string;
  inputFormat?: string;
  expectedOutputFormat?: string;
  scenarioContext?: string;
  conversationalTask?: string;
  participantRoles?: string;
  scenarioFormat?: string;
  expectedOutcomeFormat?: string;
}

interface GenerateInputs {
  documentPaths: string[];
  contexts: string[][];
  goldens: (Golden | ConversationalGolden)[];
  numGoldens: number;
}

const oneOf =
  <T extends string>(choices: readonly T[]) =>
  (value: string): T => {
    const choice = choices.find((one) => one === value.toLowerCase());
    if (choice) return choice;
    throw new InvalidArgumentError(
      `Allowed choices are ${choices.join(", ")}.`,
    );
  };

const wholeNumber = (value: string): number => {
  if (/^\d+$/.test(value.trim())) return Number(value);
  throw new InvalidArgumentError("Expected a whole number.");
};

const decimal = (value: string): number => {
  const parsed = Number(value);
  if (value.trim() !== "" && Number.isFinite(parsed)) return parsed;
  throw new InvalidArgumentError("Expected a number.");
};

export function registerGenerateCommand(program: Command): void {
  program
    .command("generate")
    .description("Generate synthetic goldens with the golden synthesizer.")
    .requiredOption(
      "--method <method>",
      `Golden generation method to use: ${METHODS.join(", ")}.`,
      oneOf(METHODS),
    )
    .requiredOption(
      "--variation <variation>",
      `Golden variation to generate: ${VARIATIONS.join(", ")}.`,
      oneOf(VARIATIONS),
    )
    .option(
      "--output-dir <directory>",
      "Directory where generated goldens will be saved.",
      "./synthetic_data",
    )
    .option(
      "--file-type <type>",
      `File type to save generated goldens as: ${FILE_TYPES.join(", ")}.`,
      oneOf(FILE_TYPES),
      "json",
    )
    .option("--file-name <name>", "Optional output filename without extension.")
    .option("--model <model>", "Model to use for generation.")
    .option("--async-mode", "Generate goldens concurrently. The default.")
    .option("--sync-mode", "Make one call to the model at a time.")
    .option(
      "--max-concurrent <number>",
      "Maximum number of concurrent calls to the model.",
      wholeNumber,
      100,
    )
    .option(
      "--include-expected",
      "Generate expected outputs or expected outcomes. The default.",
      true,
    )
    .option(
      "--no-include-expected",
      "Don't generate expected outputs or expected outcomes.",
    )
    .option(
      "--cost-tracking",
      "Print generation cost when supported by the model.",
    )
    .option(
      "--documents <path>",
      "Document path to use with --method docs. Can be passed multiple times.",
      (value: string, previous: string[] = []) => [...previous, value],
    )
    .option(
      "--contexts-file <path>",
      'JSON file shaped like [["chunk 1", "chunk 2"], ...].',
    )
    .option(
      "--goldens-file <path>",
      "Existing goldens file to augment (.json, .csv, or .jsonl).",
    )
    .option(
      "--num-goldens <number>",
      "Number of goldens to generate with --method scratch.",
      wholeNumber,
    )
    .option(
      "--max-goldens-per-context <number>",
      "Maximum goldens to generate per context.",
      wholeNumber,
      2,
    )
    .option(
      "--max-goldens-per-golden <number>",
      "Maximum goldens to generate per existing golden.",
      wholeNumber,
      2,
    )
    .option(
      "--max-contexts-per-document <number>",
      "Maximum contexts to construct per document.",
      wholeNumber,
      3,
    )
    .option(
      "--min-contexts-per-document <number>",
      "Minimum contexts to construct per document.",
      wholeNumber,
      1,
    )
    .option(
      "--chunk-size <tokens>",
      "Token chunk size for document parsing.",
      wholeNumber,
      1024,
    )
    .option(
      "--chunk-overlap <tokens>",
      "Token overlap between document chunks.",
      wholeNumber,
      0,
    )
    .option(
      "--context-quality-threshold <score>",
      "Minimum context quality threshold.",
      decimal,
      0.5,
    )
    .option(
      "--context-similarity-threshold <score>",
      "Minimum context grouping similarity threshold.",
      decimal,
      0,
    )
    .option(
      "--max-retries <number>",
      "Maximum retries for context construction quality checks.",
      wholeNumber,
      3,
    )
    .option("--scenario <text>", "Single-turn generation scenario.")
    .option("--task <text>", "Single-turn generation task.")
    .option("--input-format <text>", "Single-turn input format.")
    .option(
      "--expected-output-format <text>",
      "Single-turn expected output format.",
    )
    .option("--scenario-context <text>", "Multi-turn scenario context.")
    .option("--conversational-task <text>", "Multi-turn conversational task.")
    .option("--participant-roles <text>", "Multi-turn participant roles.")
    .option("--scenario-format <text>", "Multi-turn scenario format.")
    .option(
      "--expected-outcome-format <text>",
      "Multi-turn expected outcome format.",
    )
    .action(generate);
}

async function generate(options: GenerateOptions): Promise<void> {
  const { method } = options;
  const multiTurn = options.variation === "multi-turn";
  // Everything that can be wrong with the options, before a model is needed.
  const documentPaths =
    method === "docs" ? required(options, "documents", "--documents") : [];
  const contexts =
    method === "contexts"
      ? loadContexts(required(options, "contextsFile", "--contexts-file"))
      : [];
  const goldens =
    method === "goldens"
      ? await loadGoldens(
          required(options, "goldensFile", "--goldens-file"),
          multiTurn,
        )
      : [];
  const numGoldens =
    method === "scratch" ? required(options, "numGoldens", "--num-goldens") : 0;
  if (method === "scratch") checkScratchStyling(options, multiTurn);
  checkCanSave(options);

  const synthesizer = new Synthesizer({
    model: options.model,
    maxConcurrent: options.syncMode ? 1 : options.maxConcurrent,
    costTracking: options.costTracking,
    stylingConfig: unlessEmpty({
      scenario: options.scenario,
      task: options.task,
      inputFormat: options.inputFormat,
      expectedOutputFormat: options.expectedOutputFormat,
    }),
    conversationalStylingConfig: unlessEmpty({
      scenarioContext: options.scenarioContext,
      conversationalTask: options.conversationalTask,
      participantRoles: options.participantRoles,
      scenarioFormat: options.scenarioFormat,
      expectedOutcomeFormat: options.expectedOutcomeFormat,
    }),
  });

  const save = () =>
    synthesizer.saveAs({
      fileType: options.fileType,
      directory: options.outputDir,
      fileName: options.fileName,
    });
  try {
    await generateWith(synthesizer, options, {
      documentPaths,
      contexts,
      goldens,
      numGoldens,
    });
  } catch (error) {
    const { length } = multiTurn
      ? synthesizer.syntheticConversationalGoldens
      : synthesizer.syntheticGoldens;
    if (length > 0) {
      console.error(
        `Generating failed. Saving the ${length} goldens that were finished.`,
      );
      await save();
    }
    throw error;
  }
  await save();
}

async function generateWith(
  synthesizer: Synthesizer,
  options: GenerateOptions,
  { documentPaths, contexts, goldens, numGoldens }: GenerateInputs,
): Promise<void> {
  const { method, includeExpected } = options;
  const multiTurn = options.variation === "multi-turn";
  const { maxGoldensPerContext, maxGoldensPerGolden } = options;
  const expected = {
    includeExpectedOutput: includeExpected,
    includeExpectedOutcome: includeExpected,
  };
  if (method === "docs") {
    const args = {
      ...expected,
      documentPaths,
      maxGoldensPerContext,
      contextConstructionConfig: {
        maxContextsPerDocument: options.maxContextsPerDocument,
        minContextsPerDocument: options.minContextsPerDocument,
        chunkSize: options.chunkSize,
        chunkOverlap: options.chunkOverlap,
        contextQualityThreshold: options.contextQualityThreshold,
        contextSimilarityThreshold: options.contextSimilarityThreshold,
        maxRetries: options.maxRetries,
      },
    };
    await (multiTurn
      ? synthesizer.generateConversationalGoldensFromDocs(args)
      : synthesizer.generateGoldensFromDocs(args));
  } else if (method === "contexts") {
    const args = { ...expected, contexts, maxGoldensPerContext };
    await (multiTurn
      ? synthesizer.generateConversationalGoldensFromContexts(args)
      : synthesizer.generateGoldensFromContexts(args));
  } else if (method === "scratch") {
    await (multiTurn
      ? synthesizer.generateConversationalGoldensFromScratch({ numGoldens })
      : synthesizer.generateGoldensFromScratch({ numGoldens }));
  } else if (multiTurn) {
    await synthesizer.generateConversationalGoldensFromGoldens({
      ...expected,
      goldens: goldens as ConversationalGolden[],
      maxGoldensPerGolden,
    });
  } else {
    await synthesizer.generateGoldensFromGoldens({
      ...expected,
      goldens: goldens as Golden[],
      maxGoldensPerGolden,
    });
  }
}

function checkCanSave({
  fileType,
  fileName,
  outputDir,
}: GenerateOptions): void {
  try {
    checkSaveOptions({ fileType, fileName });
    fs.mkdirSync(outputDir, { recursive: true });
    fs.accessSync(outputDir, fs.constants.W_OK);
  } catch (error) {
    badParameter(`Can't save the goldens: ${(error as Error).message}`);
  }
}

function required<K extends keyof GenerateOptions>(
  options: GenerateOptions,
  key: K,
  flag: string,
): NonNullable<GenerateOptions[K]> {
  return (
    options[key] ??
    badParameter(
      `\`${flag}\` is required when --method is \`${options.method}\`.`,
    )
  );
}

/** Leaving a style out means something else than an empty one. */
const unlessEmpty = <T extends object>(config: T): T | undefined =>
  Object.values(config).some(Boolean) ? config : undefined;

function checkScratchStyling(
  options: GenerateOptions,
  multiTurn: boolean,
): void {
  const needed = multiTurn
    ? {
        "--scenario-context": options.scenarioContext,
        "--conversational-task": options.conversationalTask,
        "--participant-roles": options.participantRoles,
      }
    : {
        "--scenario": options.scenario,
        "--task": options.task,
        "--input-format": options.inputFormat,
      };
  const missing = Object.entries(needed)
    .filter(([, value]) => value === undefined)
    .map(([flag]) => flag);
  if (missing.length > 0)
    badParameter(`Scratch generation requires: ${missing.join(", ")}`);
}

function loadContexts(file: string): string[][] {
  if (!fs.existsSync(file)) badParameter(`Contexts file not found: ${file}`);
  let contexts: unknown;
  try {
    contexts = JSON.parse(fs.readFileSync(file, "utf-8"));
  } catch (error) {
    badParameter(
      `Contexts file must be valid JSON: ${(error as Error).message}`,
    );
  }
  const isContext = (context: unknown) =>
    Array.isArray(context) &&
    context.every((chunk) => typeof chunk === "string");
  if (!Array.isArray(contexts) || !contexts.every(isContext))
    badParameter(
      'Contexts file must be shaped like [["chunk 1", "chunk 2"], ...].',
    );
  if (!contexts.every((chunks: string[]) => chunks.some((one) => one.trim())))
    badParameter("Every context in the contexts file needs some text.");
  return contexts as string[][];
}

async function loadGoldens(
  file: string,
  multiTurn: boolean,
): Promise<(Golden | ConversationalGolden)[]> {
  if (!fs.existsSync(file)) badParameter(`Goldens file not found: ${file}`);
  const dataset = new EvaluationDataset();
  const extension = path.extname(file).toLowerCase();
  if (extension === ".json")
    await dataset.addGoldensFromJSON({ filePath: file });
  else if (extension === ".csv")
    await dataset.addGoldensFromCSV({ filePath: file });
  else if (extension === ".jsonl")
    await dataset.addGoldensFromJSONL({ filePath: file });
  else badParameter("Goldens file must be a .json, .csv, or .jsonl file.");

  const goldens = [...dataset.goldens] as (Golden | ConversationalGolden)[];
  if (goldens.length === 0)
    badParameter("Goldens file does not contain any goldens.");
  if (
    !goldens.every((golden) =>
      golden instanceof ConversationalGolden ? golden.scenario : golden.input,
    )
  )
    badParameter(
      "Every golden in the goldens file needs an `input`, or a `scenario` when it's multi-turn.",
    );
  const areMultiTurn = goldens[0] instanceof ConversationalGolden;
  if (multiTurn && !areMultiTurn)
    badParameter("`--variation multi-turn` requires conversational goldens.");
  if (!multiTurn && areMultiTurn)
    badParameter("`--variation single-turn` requires single-turn goldens.");
  return goldens;
}
