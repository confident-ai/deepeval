import { validateExpectationCoverage } from "@/evaluate/expectations";
import fs from "node:fs";
import path from "node:path";
import Papa from "papaparse";

import {
  convertGoldensToTestCases,
  convertConvoGoldensToConvoTestCases,
  goldenFromApi,
  serializeGoldenForApi,
  parseExpectations,
  parseStringList,
  serializeExpectations,
  convertConvoTestCasesToConvoGoldens,
  convertTestCasesToGoldens,
  fileTimestamp,
  formatTurns,
  goldenFromRecord,
  joinContext,
  joinRetrievalContext,
  parseToolCalls,
  pickKey,
  reconstructRetrievalContext,
  serializeModels,
  serializeRetrievalContext,
  trimAndLoadJson,
  DEFAULT_GOLDEN_KEY_NAMES,
  DELIMITER,
  type GoldenKeyNames,
} from "@/dataset/utils";
import { isConfident, wait } from "@/utils";

import { Api, Endpoints, HttpMethods } from "@/confident/api";
import { callApi, reportSuccess, resolveId } from "@/confident/v2";
import type {
  IngestionDataModel,
  IngestionTaskSummary,
} from "@/confident/ingestion";
import {
  ingestionTaskBody,
  ingestionTaskFrom,
  type CreateDatasetIngestionTaskParams,
  type DatasetIngestionTask,
} from "@/dataset/ingestion";
import {
  CreateDatasetVersionResponse,
  DatasetEvaluationRun,
  DatasetSummary,
  DatasetTarget,
  DatasetVersion,
  GetDatasetVersionsResponse,
  RunEvaluationParams,
} from "@/dataset/api";
import { ConversationalGolden, Golden } from "@/dataset/golden";
import { serializePersona } from "@/dataset/persona";
import { ConversationalTestCase, LLMTestCase } from "@/test-case";
import { asTestCaseString, asToolCalls } from "@/test-case/utils";
import type { MultiBar, SingleBar } from "cli-progress";
import {
  traceManager,
  Trace,
  BaseSpan,
  TraceSpanStatus,
} from "@/tracing/tracing";
import {
  evaluateTrace,
  countTraceMetrics,
  isDuplicateOfCase,
  primaryTraceFor,
} from "@/evaluate/trace-eval";
import { buildTestResult } from "@/evaluate/evaluate";
import { buildTestCaseEntry } from "@/evaluate/confident";
import { joinCommandLineRun } from "@/evaluate/test-run/collector";
import { finishTestRun, offerInspect } from "@/evaluate/test-run/finish";
import { resolveLocalStoreMode } from "@/sqlite-store/mode";
import { mapWithConcurrency } from "@/env-flags";
import { canCopyMetric, copyMetric } from "@/metrics/copy";
import {
  currentGoldenScope,
  scopeEachTurn,
  type EnterGolden,
} from "@/dataset/golden-scope";
import {
  resolveHyperparameters,
  type Hyperparameters,
} from "@/evaluate/hyperparameters";
import {
  exportReport,
  printResultsTable,
  printCompletionSummary,
  printHyperparametersWarning,
  newProgressMultiBar,
} from "@/evaluate/console-report";
import {
  aggregateSuccess,
  type EvaluatedCase,
  type TestResult,
} from "@/evaluate/types";
import {
  resolveAsyncConfig,
  resolveDisplayConfig,
  type AsyncConfig,
  type CacheConfig,
  type DisplayConfig,
  type ErrorConfig,
} from "@/evaluate/configs";
import type { BaseMetric } from "@/metrics/base-metrics";
import {
  Synthesizer,
  type GenerateGoldensFromContextsOptions,
  type GenerateGoldensFromDocsOptions,
  type GenerateGoldensFromScratchOptions,
} from "@/synthesizer";
import { Entrypoint, beginEvaluationRun, recordGolden } from "@/telemetry";

export type GoldenUnion = Golden | ConversationalGolden;
export type GoldenUnionArray = Golden[] | ConversationalGolden[];
export type TestCaseUnion = LLMTestCase | ConversationalTestCase;
export type TestCaseUnionArray = LLMTestCase[] | ConversationalTestCase[];

interface WithSynthesizer {
  /** Defaults to a new one with no options. */
  synthesizer?: Synthesizer;
}

export interface LoadGoldensOptions {
  filePath: string;
  /** Anything left out keeps its {@link DEFAULT_GOLDEN_KEY_NAMES} default. */
  keys?: Partial<GoldenKeyNames>;
  /** Splits a `context` written as one delimited string rather than an array. */
  contextDelimiter?: string;
  retrievalContextDelimiter?: string;
  encoding?: BufferEncoding;
}

export const VALID_FILE_TYPES = ["csv", "json", "jsonl"] as const;
export type DatasetFileType = (typeof VALID_FILE_TYPES)[number];

const SINGLE_TURN_COLUMNS = [
  "input",
  "actual_output",
  "expected_output",
  "retrieval_context",
  "context",
  "name",
  "comments",
  "source_file",
  "source_files",
  "tags",
  "expected_labels",
  "tools_called",
  "expected_tools",
  "token_cost",
  "input_token_count",
  "output_token_count",
  "additional_metadata",
  "custom_column_key_values",
  "expectations",
];

const MULTI_TURN_COLUMNS = [
  "scenario",
  "turns",
  "expected_outcome",
  "expected_tools",
  "user_description",
  "persona",
  "context",
  "name",
  "comments",
  "source_files",
  "tags",
  "expected_labels",
  "additional_metadata",
  "custom_column_key_values",
  "expectations",
];

const asJsonCell = (value: unknown): string | null =>
  value == null ? null : JSON.stringify(value);

/** No tools isn't the same as not saying which. */
const toolRecords = (tools: object[] | undefined) =>
  tools ? (serializeModels(tools) ?? []) : null;

/** A byte order mark, which Excel adds, isn't part of the first value. */
const withoutBom = (contents: string) => contents.replace(/^\uFEFF/, "");

function singleTurnRecord(
  golden: Golden,
  fileType: DatasetFileType,
): Record<string, unknown> {
  return {
    input: golden.input ?? null,
    actual_output: golden.actualOutput ?? null,
    expected_output: golden.expectedOutput ?? null,
    // jsonl flattens the list fields to delimited strings, as Python's does.
    retrieval_context:
      (fileType === "jsonl"
        ? joinRetrievalContext(golden.retrievalContext)
        : serializeRetrievalContext(golden.retrievalContext)) ?? null,
    context:
      (fileType === "jsonl" ? joinContext(golden.context) : golden.context) ??
      null,
    name: golden.name ?? null,
    comments: golden.comments ?? null,
    source_file: golden.sourceFile ?? null,
    source_files: golden.sourceFiles ?? null,
    tags: golden.tags ?? null,
    expected_labels: golden.expectedLabels ?? null,
    tools_called: toolRecords(golden.toolsCalled),
    expected_tools: toolRecords(golden.expectedTools),
    token_cost: golden.tokenCost ?? null,
    input_token_count: golden.inputTokenCount ?? null,
    output_token_count: golden.outputTokenCount ?? null,
    additional_metadata: golden.additionalMetadata ?? null,
    custom_column_key_values: golden.customColumnKeyValues ?? null,
    expectations: serializeExpectations(golden.expectations),
  };
}

function multiTurnRecord(
  golden: ConversationalGolden,
): Record<string, unknown> {
  return {
    scenario: golden.scenario ?? null,
    turns: golden.turns?.length ? JSON.parse(formatTurns(golden.turns)) : null,
    expected_outcome: golden.expectedOutcome ?? null,
    expected_tools: toolRecords(golden.expectedTools),
    user_description: golden.userDescription ?? null,
    persona: serializePersona(golden.persona),
    context: golden.context ?? null,
    name: golden.name ?? null,
    comments: golden.comments ?? null,
    source_files: golden.sourceFiles ?? null,
    tags: golden.tags ?? null,
    expected_labels: golden.expectedLabels ?? null,
    additional_metadata: golden.additionalMetadata ?? null,
    custom_column_key_values: golden.customColumnKeyValues ?? null,
    expectations: serializeExpectations(golden.expectations),
  };
}

function singleTurnCsvRow(golden: Golden): (string | null)[] {
  return [
    golden.input ?? null,
    golden.actualOutput ?? null,
    golden.expectedOutput ?? null,
    joinRetrievalContext(golden.retrievalContext) ?? null,
    joinContext(golden.context) ?? null,
    golden.name ?? null,
    golden.comments ?? null,
    golden.sourceFile ?? null,
    joinContext(golden.sourceFiles) || null,
    joinContext(golden.tags) || null,
    asJsonCell(golden.expectedLabels),
    asJsonCell(toolRecords(golden.toolsCalled)),
    asJsonCell(toolRecords(golden.expectedTools)),
    golden.tokenCost == null ? null : String(golden.tokenCost),
    golden.inputTokenCount == null ? null : String(golden.inputTokenCount),
    golden.outputTokenCount == null ? null : String(golden.outputTokenCount),
    asJsonCell(golden.additionalMetadata),
    asJsonCell(golden.customColumnKeyValues),
    asJsonCell(serializeExpectations(golden.expectations)),
  ];
}

function multiTurnCsvRow(golden: ConversationalGolden): (string | null)[] {
  return [
    golden.scenario ?? null,
    golden.turns ? formatTurns(golden.turns) : null,
    golden.expectedOutcome ?? null,
    asJsonCell(toolRecords(golden.expectedTools)),
    golden.userDescription ?? null,
    asJsonCell(serializePersona(golden.persona)),
    joinContext(golden.context) ?? null,
    golden.name ?? null,
    golden.comments ?? null,
    joinContext(golden.sourceFiles) || null,
    joinContext(golden.tags) || null,
    asJsonCell(golden.expectedLabels),
    asJsonCell(golden.additionalMetadata),
    asJsonCell(golden.customColumnKeyValues),
    asJsonCell(serializeExpectations(golden.expectations)),
  ];
}

/** The `evalsIterator()` loops that are running, of any dataset. */
const runningLoops = new Set<object>();

/** What Papa reports as an error, but reads right. */
const READABLE_CSV = ["UndetectableDelimiter", "TooFewFields"];

function parseCsv(contents: string): Papa.ParseResult<Record<string, string>> {
  const parsed = Papa.parse<Record<string, string>>(withoutBom(contents), {
    header: true,
    skipEmptyLines: true,
  });
  const error = parsed.errors.find(({ code }) => !READABLE_CSV.includes(code));
  if (error) throw new Error(`CSV parse error: ${error.message}`);
  return parsed;
}

async function readJsonArray(
  filePath: string,
  encoding: BufferEncoding,
): Promise<Record<string, unknown>[]> {
  let contents: string;
  try {
    contents = await fs.promises.readFile(filePath, encoding);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      throw new Error(`The file ${filePath} was not found.`);
    }
    throw error;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(withoutBom(contents));
  } catch {
    throw new Error(`The file ${filePath} is not a valid JSON file.`);
  }
  if (!Array.isArray(parsed)) {
    throw new Error(`The file ${filePath} must contain an array of objects.`);
  }
  return parsed as Record<string, unknown>[];
}

/**
 * Its goldens are typed by the ones passed in. To pull or load some, name their
 * kind instead: `new EvaluationDataset<Golden[]>()`.
 */
export class EvaluationDataset<
  Goldens extends GoldenUnionArray = GoldenUnionArray,
> {
  private _multiTurn: boolean | null = null;
  private _alias: string | null = null;
  private _id: string | null = null;
  private _version: string | null = null;
  /** The project it was pulled from, unless that's the API key's own. */
  private _projectId?: string;

  private _goldens: Golden[] = [];
  private _conversationalGoldens: ConversationalGolden[] = [];

  private _llmTestCases: LLMTestCase[] = [];
  private _conversationalTestCases: ConversationalTestCase[] = [];
  private _evalResults: TestResult[] = [];
  /** One for each `evalsIterator()` loop that's running, by its id. */
  private readonly _registerTask = new Map<
    object,
    (task: Promise<unknown>) => void
  >();

  /** Used for every call to Confident AI about this dataset. */
  private confidentApiKey?: string;

  /** An empty list says nothing about the kind of golden to come. */
  constructor(params?: { goldens?: never[]; confidentApiKey?: string });
  constructor(params: { goldens?: Goldens; confidentApiKey?: string });
  constructor(params: { goldens?: Goldens; confidentApiKey?: string } = {}) {
    this.confidentApiKey = params.confidentApiKey;
    this._alias = null;
    this._id = null;
    this._version = null;
    const goldens = params.goldens ?? [];
    if (goldens.length > 0) {
      this._multiTurn = goldens[0] instanceof ConversationalGolden;
    }
    this._goldens = [];
    this._conversationalGoldens = [];
    for (const golden of goldens) {
      golden._datasetRank = goldens.length;
      if (this._multiTurn) {
        this._addConversationalGolden(golden);
      } else {
        this._addGolden(golden);
      }
    }
    this._llmTestCases = [];
    this._conversationalTestCases = [];
  }

  private api(): Api {
    return new Api(this.confidentApiKey);
  }

  toString(): string {
    return `${this.constructor.name}(test_cases=${JSON.stringify(
      this.testCases,
    )}, goldens=${JSON.stringify(this.goldens)}, _alias=${this._alias}, _id=${
      this._id
    }, _multi_turn=${this._multiTurn})`;
  }

  ////////////////////////////////////////////////////////
  // Golden Properties
  ////////////////////////////////////////////////////////

  get goldens(): Goldens {
    return (
      this._multiTurn ? this._conversationalGoldens : this._goldens
    ) as Goldens;
  }

  set goldens(goldens: Goldens) {
    const prevGoldens = this._goldens;
    const prevConvGoldens = this._conversationalGoldens;
    const prevMultiTurn = this._multiTurn;
    this._goldens = [];
    this._conversationalGoldens = [];
    try {
      for (const golden of goldens) {
        if (
          !(golden instanceof Golden) &&
          !(golden instanceof ConversationalGolden)
        ) {
          throw new TypeError(
            "Your goldens must be instances of either ConversationalGolden or Golden",
          );
        }
        golden._datasetAlias = this._alias ?? undefined;
        golden._datasetId = this._id ?? undefined;
        golden._datasetVersion = this._version ?? undefined;
        golden._datasetRank = goldens.length;
        if (this._multiTurn) {
          this._addConversationalGolden(golden);
        } else {
          this.addGolden(golden);
        }
      }
    } catch (e) {
      this._goldens = prevGoldens;
      this._conversationalGoldens = prevConvGoldens;
      this._multiTurn = prevMultiTurn;
      throw e;
    }
  }

  addGolden(golden: GoldenUnion): void {
    if (golden instanceof Golden) {
      if (
        this._conversationalGoldens.length > 0 ||
        this._conversationalTestCases.length > 0
      ) {
        throw new TypeError("You cannot add 'Golden' to a multi-turn dataset.");
      }
      this._multiTurn = false;
      this._addGolden(golden);
    } else {
      if (this._goldens.length > 0 || this._llmTestCases.length > 0) {
        throw new TypeError(
          "You cannot add 'ConversationalGolden' to a single-turn dataset.",
        );
      }
      this._multiTurn = true;
      this._addConversationalGolden(golden);
    }
  }

  private _addGolden(golden: GoldenUnion): void {
    if (golden instanceof Golden) {
      this._goldens.push(golden);
    } else {
      throw new TypeError(
        "You cannot add a multi-turn ConversationalGolden to a single-turn dataset. You can only add a Golden.",
      );
    }
  }

  private _addConversationalGolden(golden: GoldenUnion): void {
    if (golden instanceof ConversationalGolden) {
      this._conversationalGoldens.push(golden);
    } else {
      throw new TypeError(
        "You cannot add a single-turn Golden to a multi-turn dataset. You can only add a ConversationalGolden.",
      );
    }
  }

  ////////////////////////////////////////////////////////
  // Test Case Properties
  ////////////////////////////////////////////////////////

  get testCases(): TestCaseUnionArray {
    return this._multiTurn ? this._conversationalTestCases : this._llmTestCases;
  }

  set testCases(testCases: TestCaseUnionArray) {
    const llmTestCases: LLMTestCase[] = [];
    const conversationalTestCases: ConversationalTestCase[] = [];

    for (const testCase of testCases) {
      if (
        !(testCase instanceof LLMTestCase) &&
        !(testCase instanceof ConversationalTestCase)
      ) {
        continue;
      }

      testCase._datasetAlias = this._alias ?? undefined;
      testCase._datasetId = this._id ?? undefined;
      testCase._datasetVersion = this._version ?? undefined;

      if (testCase instanceof LLMTestCase) {
        testCase._datasetRank = llmTestCases.length;
        llmTestCases.push(testCase);
      } else if (testCase instanceof ConversationalTestCase) {
        testCase._datasetRank = conversationalTestCases.length;
        conversationalTestCases.push(testCase);
      }
    }

    this._llmTestCases = llmTestCases;
    this._conversationalTestCases = conversationalTestCases;
  }

  addTestCase(testCase: TestCaseUnion): void {
    testCase._datasetAlias = this._alias ?? undefined;
    testCase._datasetId = this._id ?? undefined;
    testCase._datasetVersion = this._version ?? undefined;
    if (testCase instanceof LLMTestCase) {
      if (
        this._conversationalGoldens.length > 0 ||
        this._conversationalTestCases.length > 0
      ) {
        throw new TypeError(
          "You cannot add 'LLMTestCase' to a multi-turn dataset.",
        );
      }
      testCase._datasetRank = this._llmTestCases.length;
      this._llmTestCases.push(testCase);
    } else if (testCase instanceof ConversationalTestCase) {
      if (this._goldens.length > 0 || this._llmTestCases.length > 0) {
        throw new TypeError(
          "You cannot add 'ConversationalTestCase' to a single-turn dataset.",
        );
      }
      this._multiTurn = true;
      testCase._datasetRank = this._conversationalTestCases.length;
      this._conversationalTestCases.push(testCase);
    }
  }

  ////////////////////////////////////////////////////////
  // Push and Pull Methods
  ////////////////////////////////////////////////////////

  async pull(params: {
    alias: string;
    finalized?: boolean;
    autoConvertGoldensToTestCases?: boolean;
    /** Pull one of the public datasets, instead of your project's. */
    public?: boolean;
    version?: string;
    projectId?: string;
  }): Promise<void> {
    const {
      alias,
      finalized = true,
      autoConvertGoldensToTestCases = false,
      public: isPublic = false,
      version,
      projectId,
    } = params;
    if (!this.confidentApiKey && !isConfident()) {
      throw new Error("Set CONFIDENT_API_KEY to pull dataset.");
    }
    console.log(`Pulling '${alias}' from Confident AI...`);

    const api = this.api();
    const startTime = performance.now();
    const queryParams: Record<string, string> = {
      finalized: finalized.toString().toLowerCase(),
      public: isPublic.toString(),
    };
    if (version !== undefined) {
      queryParams.version = version;
    }
    const result = await api.sendRequest(
      HttpMethods.GET,
      Endpoints.DATASET_ALIAS_ENDPOINT,
      undefined,
      queryParams,
      undefined,
      { alias },
      projectId,
    );

    const datasetData = result.data || result;

    const multiTurn = datasetData.goldens == null;
    const goldens = (
      (multiTurn ? datasetData.conversationalGoldens : datasetData.goldens) ??
      []
    ).map((golden: Record<string, any>) =>
      goldenFromApi(golden, multiTurn),
    ) as GoldenUnionArray;

    this._alias = alias;
    this._id = datasetData.id;
    this._version = datasetData.version ?? null;
    this._projectId = projectId;
    this._multiTurn = multiTurn;
    this._goldens = [];
    this._conversationalGoldens = [];
    this.testCases = [];

    if (autoConvertGoldensToTestCases) {
      if (multiTurn) {
        this._conversationalTestCases = convertConvoGoldensToConvoTestCases(
          goldens as ConversationalGolden[],
          alias,
          datasetData.id,
          this._version ?? undefined,
        );
      } else {
        this._llmTestCases = convertGoldensToTestCases(
          goldens as Golden[],
          alias,
          datasetData.id,
          this._version ?? undefined,
        );
      }
    } else {
      // Also marks each golden with the dataset it came from.
      this.goldens = goldens as Goldens;
    }

    const endTime = performance.now();
    const timeTaken = ((endTime - startTime) / 1000).toFixed(2);
    console.log(`Done! (${timeTaken}s)`);
  }

  async push(params: {
    alias: string;
    finalized?: boolean;
    version?: string;
    projectId?: string;
  }): Promise<void> {
    const { alias, finalized = true, version, projectId } = params;
    if (this.goldens.length === 0) {
      throw new Error(
        "Unable to push empty dataset to Confident AI, there must be at least one golden in dataset.",
      );
    }
    const api = this.api();
    const goldens = (this.goldens as GoldenUnion[]).map(serializeGoldenForApi);
    const body = {
      finalized,
      ...(this._multiTurn ? { conversationalGoldens: goldens } : { goldens }),
      ...(version !== undefined ? { version } : {}),
    };
    console.log(`Pushing '${alias}' to Confident AI...`);
    const result = await api.sendRequest(
      HttpMethods.POST,
      Endpoints.DATASET_ALIAS_ENDPOINT,
      body,
      undefined,
      undefined,
      { alias },
      projectId,
    );
    const link = result?.link;
    if (link) {
      console.log(
        `✅ Dataset successfully pushed to Confident AI! View at: ${link}`,
      );
    }
  }

  ////////////////////////////////////////////////////////
  // Version Methods
  ////////////////////////////////////////////////////////

  async createVersion(params: {
    alias: string;
    projectId?: string;
  }): Promise<CreateDatasetVersionResponse> {
    const { alias, projectId } = params;
    const api = this.api();
    // The response only has the version's own id, not the dataset's.
    const datasetId =
      alias === this._alias && projectId === this._projectId && this._id
        ? this._id
        : (await this.resolveDataset({ alias, projectId })).datasetId;
    const result = await api.sendRequest(
      HttpMethods.POST,
      Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
      {},
      undefined,
      undefined,
      { alias },
      projectId,
    );
    const data = (result?.data ?? result) as CreateDatasetVersionResponse;
    this._id = datasetId;
    this._alias = alias;
    this._version = data.version;
    this._projectId = projectId;
    console.log(`✅ New Dataset version successfully created: ${data.version}`);
    return data;
  }

  async getVersions(params: {
    alias: string;
    projectId?: string;
  }): Promise<DatasetVersion[]> {
    const { alias, projectId } = params;
    const api = this.api();
    const result = await api.sendRequest(
      HttpMethods.GET,
      Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { alias },
      projectId,
    );
    const data = (result?.data ?? result) as GetDatasetVersionsResponse;
    return data.versions ?? [];
  }

  ////////////////////////////////////////////////////////
  // Queue Methods
  ////////////////////////////////////////////////////////

  async queue(params: {
    alias: string;
    goldens: Array<Golden | ConversationalGolden>;
    printResponse?: boolean;
    projectId?: string;
  }): Promise<void> {
    const { alias, goldens, printResponse = true, projectId } = params;
    if (!goldens || goldens.length === 0) {
      throw new Error(
        `Can't queue empty list of goldens to dataset with alias: ${alias} on Confident AI.`,
      );
    }
    const api = this.api();
    const bodies = goldens.map(serializeGoldenForApi);
    const body =
      goldens[0] instanceof ConversationalGolden
        ? { conversationalGoldens: bodies }
        : { goldens: bodies };

    console.log(
      `Queueing ${goldens.length} golden(s) to '${alias}' on Confident AI...`,
    );

    const result = await api.sendRequest(
      HttpMethods.POST,
      Endpoints.DATASET_ALIAS_QUEUE_ENDPOINT,
      body,
      undefined,
      undefined,
      { alias },
      projectId,
    );

    const link = result?.link;
    if (link && printResponse) {
      console.log(
        `✅ Goldens successfully queued to Confident AI! Annotate & finalize at: ${link}`,
      );
    }
  }

  async delete(alias: string, projectId?: string): Promise<void> {
    const api = this.api();
    await api.sendRequest(
      HttpMethods.DELETE,
      Endpoints.DATASET_ALIAS_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { alias },
      projectId,
    );
    console.log("✅ Dataset successfully deleted from Confident AI!");
  }

  ////////////////////////////////////////////////////////
  // Golden Mutation Methods
  ////////////////////////////////////////////////////////

  async updateGolden(params: {
    golden: GoldenUnion;
    finalized?: boolean;
    projectId?: string;
    alias?: string;
  }): Promise<void> {
    const { golden, finalized = true, alias } = params;
    const projectId = params.projectId ?? this.projectOf(alias);
    const datasetAlias = alias ?? this._alias;
    if (!golden.id || !datasetAlias) {
      throw new Error(
        "Cannot update a golden without an id and alias. Pull the dataset first so it carries alias and golden ids assigned by Confident AI, or pass the alias and golden id directly.",
      );
    }
    const api = this.api();
    const body = {
      // The API keeps what's left out of these, so clearing them takes a null.
      expectations: null,
      sourceFile: golden instanceof Golden ? null : undefined,
      ...serializeGoldenForApi(golden),
      finalized,
    };
    await api.sendRequest(
      HttpMethods.PUT,
      Endpoints.GOLDEN_ENDPOINT,
      body,
      undefined,
      undefined,
      { goldenId: golden.id, alias: datasetAlias },
      projectId,
    );
    console.log("✅ Golden successfully updated on Confident AI!");
  }

  async deleteGolden(params: {
    golden: GoldenUnion | string;
    projectId?: string;
    alias?: string;
  }): Promise<void> {
    const { golden, alias } = params;
    const projectId = params.projectId ?? this.projectOf(alias);
    const datasetAlias = alias ?? this._alias;
    const goldenId = typeof golden === "string" ? golden : golden.id;
    if (!goldenId || !datasetAlias) {
      throw new Error(
        "Cannot delete a golden without an id and alias. Pull the dataset first so it carries alias and golden ids assigned by Confident AI, or pass the alias and golden id directly.",
      );
    }
    const api = this.api();
    await api.sendRequest(
      HttpMethods.DELETE,
      Endpoints.GOLDEN_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { goldenId, alias: datasetAlias },
      projectId,
    );
    console.log("✅ Golden successfully deleted from Confident AI!");
  }

  /** Add one golden. Returns its id, which is also set on the golden. */
  async pushGolden({
    golden,
    finalized = true,
    version,
    ...target
  }: {
    golden: GoldenUnion;
    /** When false, it waits on the platform for review. */
    finalized?: boolean;
    /** The version to add it to. Defaults to the latest. */
    version?: string;
  } & DatasetTarget): Promise<string> {
    const { datasetId, projectId } = await this.resolveDataset(target);
    const { data, link } = await callApi<{ id: string }>(this.api(), {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_DATASET_GOLDENS_ENDPOINT,
      path: { datasetId },
      body: {
        golden: { ...serializeGoldenForApi(golden), finalized },
        version,
      },
      projectId,
    });
    golden.id = data.id;
    reportSuccess("Golden successfully pushed!", link);
    return data.id;
  }

  async getGolden({
    goldenId,
    ...target
  }: { goldenId: string } & DatasetTarget): Promise<Goldens[number]> {
    const { alias, datasetId, projectId } = await this.resolveDataset(target);
    const { data } = await callApi<Record<string, any>>(this.api(), {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_DATASET_GOLDEN_ENDPOINT,
      path: { datasetId, goldenId },
      projectId,
    });
    const golden = goldenFromApi(data);
    golden._datasetAlias = alias;
    golden._datasetId = datasetId;
    return golden as Goldens[number];
  }

  ////////////////////////////////////////////////////////
  // Platform Methods
  ////////////////////////////////////////////////////////

  /** Every dataset in your project. */
  static async list({
    confidentApiKey,
    projectId,
  }: { confidentApiKey?: string; projectId?: string } = {}): Promise<
    DatasetSummary[]
  > {
    const { data } = await callApi<{ datasets: DatasetSummary[] }>(
      new Api(confidentApiKey),
      {
        method: HttpMethods.GET,
        endpoint: Endpoints.V2_DATASETS_ENDPOINT,
        projectId,
      },
    );
    return data.datasets;
  }

  /**
   * Start a test run on the platform, which gets an answer for every golden
   * from a prompt or a connected agent and scores it. This returns as soon as
   * the run starts, so see its results on the platform.
   */
  async runEvaluation({
    alias,
    datasetId,
    projectId,
    generationConfig,
    ...body
  }: RunEvaluationParams): Promise<DatasetEvaluationRun> {
    const target = await this.resolveDataset({ alias, datasetId, projectId });
    const { data, link } = await callApi<DatasetEvaluationRun>(this.api(), {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_DATASET_RUN_ENDPOINT,
      path: { datasetId: target.datasetId },
      body: {
        ...body,
        maxConcurrentGeneration: generationConfig?.maxConcurrent,
        generationTimeout: generationConfig?.timeout,
        numGenerations: generationConfig?.numGenerations,
      },
      projectId: target.projectId,
    });
    reportSuccess(
      `Evaluation of ${data.testCaseCount} test cases successfully started!`,
      link,
    );
    return data;
  }

  ////////////////////////////////////////////////////////
  // Ingestion Task Methods
  ////////////////////////////////////////////////////////

  /**
   * Add goldens to a dataset from traces, spans or threads as they come in.
   * Returns the task's id.
   */
  async createIngestionTask({
    alias,
    datasetId,
    projectId,
    ...settings
  }: CreateDatasetIngestionTaskParams & DatasetTarget): Promise<string> {
    const body = ingestionTaskBody(settings);
    const target = await this.resolveDataset({ alias, datasetId, projectId });
    const { data, link } = await callApi<{ id: string }>(this.api(), {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_DATASET_INGESTION_TASKS_ENDPOINT,
      path: { datasetId: target.datasetId },
      body,
      projectId: target.projectId,
    });
    reportSuccess("Ingestion task successfully created!", link);
    return data.id;
  }

  async listIngestionTasks({
    dataModel,
    ...target
  }: { dataModel?: IngestionDataModel } & DatasetTarget = {}): Promise<
    IngestionTaskSummary[]
  > {
    const { datasetId, projectId } = await this.resolveDataset(target);
    const { data } = await callApi<{
      datasetIngestionTasks: IngestionTaskSummary[];
    }>(this.api(), {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_DATASET_INGESTION_TASKS_ENDPOINT,
      path: { datasetId },
      query: { dataModel },
      projectId,
    });
    return data.datasetIngestionTasks;
  }

  async getIngestionTask({
    taskId,
    ...target
  }: { taskId: string } & DatasetTarget): Promise<DatasetIngestionTask> {
    const { datasetId, projectId } = await this.resolveDataset(target);
    const { data } = await callApi<Record<string, any>>(this.api(), {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_DATASET_INGESTION_TASK_ENDPOINT,
      path: { datasetId, datasetIngestionTaskId: taskId },
      projectId,
    });
    return ingestionTaskFrom(data);
  }

  /**
   * What's left out stays as it is, and `null` clears a setting. Clear tags
   * with an empty list.
   */
  async updateIngestionTask({
    taskId,
    alias,
    datasetId,
    projectId,
    ...settings
  }: { taskId: string } & Partial<CreateDatasetIngestionTaskParams> &
    DatasetTarget): Promise<DatasetIngestionTask> {
    const body = ingestionTaskBody(settings);
    const target = await this.resolveDataset({ alias, datasetId, projectId });
    const { data, link } = await callApi<Record<string, any>>(this.api(), {
      method: HttpMethods.PUT,
      endpoint: Endpoints.V2_DATASET_INGESTION_TASK_ENDPOINT,
      path: { datasetId: target.datasetId, datasetIngestionTaskId: taskId },
      body,
      projectId: target.projectId,
    });
    reportSuccess("Ingestion task successfully updated!", link);
    return ingestionTaskFrom(data);
  }

  /** Goldens the task already added are kept. */
  async deleteIngestionTask({
    taskId,
    ...target
  }: { taskId: string } & DatasetTarget): Promise<void> {
    const { datasetId, projectId } = await this.resolveDataset(target);
    await callApi(this.api(), {
      method: HttpMethods.DELETE,
      endpoint: Endpoints.V2_DATASET_INGESTION_TASK_ENDPOINT,
      path: { datasetId, datasetIngestionTaskId: taskId },
      projectId,
    });
    reportSuccess("Ingestion task successfully deleted!");
  }

  /** The pulled dataset's, for a call that doesn't name another one. */
  private projectOf(alias: string | undefined): string | undefined {
    return alias === undefined ? this._projectId : undefined;
  }

  private async resolveDataset({
    alias,
    datasetId,
    projectId,
  }: DatasetTarget): Promise<{
    alias?: string;
    datasetId: string;
    projectId?: string;
  }> {
    if (alias !== undefined && datasetId !== undefined)
      throw new Error("Pass either 'alias' or 'datasetId', not both.");
    if (datasetId !== undefined) return { datasetId, projectId };
    const project = projectId ?? this.projectOf(alias);
    const datasetAlias = alias ?? this._alias;
    if (!datasetAlias)
      throw new Error(
        "Pass the dataset's 'alias' or 'datasetId', or pull the dataset first.",
      );
    return {
      alias: datasetAlias,
      projectId: project,
      datasetId: await resolveId(this.api(), {
        endpoint: Endpoints.V2_DATASETS_ENDPOINT,
        key: "datasets",
        field: "alias",
        value: datasetAlias,
        resource: "dataset",
        projectId: project,
      }),
    };
  }

  /** A column the file lacks stays unset, so a metric still reports it missing. */
  async addTestCasesFromCSV({
    filePath,
    inputCol = "input",
    actualOutputCol = "actual_output",
    expectedOutputCol = "expected_output",
    expectationsCol = "expectations",
    contextCol = "context",
    contextDelimiter = DELIMITER,
    retrievalContextCol = "retrieval_context",
    retrievalContextDelimiter = DELIMITER,
    toolsCalledCol = "tools_called",
    expectedToolsCol = "expected_tools",
    additionalMetadataCol = "additional_metadata",
    encoding = "utf-8",
  }: {
    filePath: string;
    inputCol?: string;
    actualOutputCol?: string;
    expectedOutputCol?: string;
    expectationsCol?: string;
    contextCol?: string;
    contextDelimiter?: string;
    retrievalContextCol?: string;
    retrievalContextDelimiter?: string;
    toolsCalledCol?: string;
    expectedToolsCol?: string;
    additionalMetadataCol?: string;
    encoding?: BufferEncoding;
  }): Promise<LLMTestCase[]> {
    const csvData = await fs.promises.readFile(filePath, encoding);
    const { data, meta } = parseCsv(csvData);

    const columns = new Set(meta.fields ?? []);
    /** Undefined when the file has no such column at all. */
    const cell = (row: Record<string, string>, col: string) =>
      columns.has(col) ? row[col] : undefined;

    /** An empty cell says that there were none. */
    const tools = (row: Record<string, string>, col: string) =>
      columns.has(col) ? parseToolCalls(row[col] || []) : undefined;

    const testCases = data.map((row) => {
      const context = cell(row, contextCol);
      const retrievalContext = cell(row, retrievalContextCol);
      const metadata = cell(row, additionalMetadataCol);
      return new LLMTestCase({
        input: row[inputCol],
        actualOutput: row[actualOutputCol] || undefined,
        expectedOutput: cell(row, expectedOutputCol) || undefined,
        expectations: parseExpectations(cell(row, expectationsCol)),
        context: parseStringList(context, contextDelimiter),
        retrievalContext: reconstructRetrievalContext(
          parseStringList(retrievalContext, retrievalContextDelimiter),
        ),
        toolsCalled: tools(row, toolsCalledCol),
        expectedTools: tools(row, expectedToolsCol),
        additionalMetadata: metadata ? trimAndLoadJson(metadata) : undefined,
      });
    });

    for (const testCase of testCases) {
      this.addTestCase(testCase);
    }
    return testCases;
  }

  async addGoldensFromJSON(
    options: LoadGoldensOptions,
  ): Promise<GoldenUnionArray> {
    const records = await readJsonArray(
      options.filePath,
      options.encoding ?? "utf-8",
    );
    return this._addGoldensFromRecords(records, options);
  }

  /** Blank lines are skipped; any other bad line fails with its number. */
  async addGoldensFromJSONL(
    options: LoadGoldensOptions,
  ): Promise<GoldenUnionArray> {
    const contents = await fs.promises.readFile(
      options.filePath,
      options.encoding ?? "utf-8",
    );
    const records = withoutBom(contents)
      .split("\n")
      .map((line, index) => ({ line: line.trim(), lineNumber: index + 1 }))
      .filter(({ line }) => line.length > 0)
      .map(({ line, lineNumber }) => {
        try {
          return JSON.parse(line) as Record<string, unknown>;
        } catch {
          throw new Error(
            `The file ${options.filePath} contains invalid JSON on line ${lineNumber}.`,
          );
        }
      });
    return this._addGoldensFromRecords(records, options);
  }

  private _addGoldensFromRecords(
    records: Record<string, unknown>[],
    options: LoadGoldensOptions,
  ): GoldenUnionArray {
    const keys = { ...DEFAULT_GOLDEN_KEY_NAMES, ...options.keys };
    const delimiters = {
      context: options.contextDelimiter ?? DELIMITER,
      retrievalContext: options.retrievalContextDelimiter ?? DELIMITER,
    };
    const goldens = records.map((record) =>
      goldenFromRecord(record, keys, delimiters),
    );
    for (const golden of goldens) {
      this.addGolden(golden);
    }
    return goldens as GoldenUnionArray;
  }

  /** Cells holding a list are split on their delimiter, defaulting to `|`. */
  async addGoldensFromCSV(
    options: LoadGoldensOptions,
  ): Promise<GoldenUnionArray> {
    const keys = { ...DEFAULT_GOLDEN_KEY_NAMES, ...options.keys };
    const csvData = await fs.promises.readFile(
      options.filePath,
      options.encoding ?? "utf-8",
    );
    const { data, meta } = parseCsv(csvData);

    // An empty cell reads as unset, except in a list column, where it is [].
    const listColumns = new Set([keys.context, keys.retrievalContext]);
    const jsonColumns = new Set([
      keys.additionalMetadata,
      keys.customColumnKeyValues,
      keys.expectedLabels,
      keys.persona,
    ]);
    const records = data.map((row) => {
      const record: Record<string, unknown> = {};
      for (const column of meta.fields ?? []) {
        const value = row[column];
        // The row ended before this column.
        if (value === undefined) continue;
        if (value === "" && !listColumns.has(column)) continue;
        // Only a persona this SDK saved is JSON.
        if (column === keys.persona && !value.trim().startsWith("{")) continue;
        record[column] =
          jsonColumns.has(column) && value ? trimAndLoadJson(value) : value;
      }
      return record;
    });

    return this._addGoldensFromRecords(records, options);
  }

  /** Every object needs an input and an actual output, unlike a golden. */
  async addTestCasesFromJSON(
    options: LoadGoldensOptions,
  ): Promise<LLMTestCase[]> {
    const keys = { ...DEFAULT_GOLDEN_KEY_NAMES, ...options.keys };
    const delimiters = {
      context: options.contextDelimiter ?? DELIMITER,
      retrievalContext: options.retrievalContextDelimiter ?? DELIMITER,
    };
    const records = await readJsonArray(
      options.filePath,
      options.encoding ?? "utf-8",
    );

    const goldens = records.map((record) => {
      if (
        pickKey(record, keys.input) === undefined ||
        pickKey(record, keys.actualOutput) === undefined
      ) {
        throw new Error(
          `Required keys '${keys.input}' and '${keys.actualOutput}' are missing in one or more JSON objects.`,
        );
      }
      const golden = goldenFromRecord(record, keys, delimiters) as Golden;
      // What a golden leaves open, a test case has: no tools were called.
      golden.toolsCalled ??= [];
      golden.expectedTools ??= [];
      return golden;
    });

    const testCases = convertGoldensToTestCases(goldens);
    for (const testCase of testCases) {
      this.addTestCase(testCase);
    }
    return testCases;
  }

  ////////////////////////////////////////////////////////
  // Generating Goldens
  ////////////////////////////////////////////////////////

  /** Add single-turn goldens generated from documents. Returns the new ones. */
  async generateGoldensFromDocs({
    synthesizer,
    ...options
  }: GenerateGoldensFromDocsOptions & WithSynthesizer): Promise<Golden[]> {
    return this.addGenerated(synthesizer, (one) =>
      one.generateGoldensFromDocs(options),
    );
  }

  /** Add single-turn goldens generated from contexts. Returns the new ones. */
  async generateGoldensFromContexts({
    synthesizer,
    ...options
  }: GenerateGoldensFromContextsOptions & WithSynthesizer): Promise<Golden[]> {
    return this.addGenerated(synthesizer, (one) =>
      one.generateGoldensFromContexts(options),
    );
  }

  /**
   * Add single-turn goldens generated from a description. Needs a `synthesizer`
   * with a `stylingConfig`. Returns the new ones.
   */
  async generateGoldensFromScratch({
    synthesizer,
    ...options
  }: GenerateGoldensFromScratchOptions & WithSynthesizer): Promise<Golden[]> {
    return this.addGenerated(synthesizer, (one) =>
      one.generateGoldensFromScratch(options),
    );
  }

  private async addGenerated(
    synthesizer: Synthesizer | undefined,
    generate: (synthesizer: Synthesizer) => Promise<Golden[]>,
  ): Promise<Golden[]> {
    // Before paying for goldens that couldn't be added.
    if (this._multiTurn)
      throw new TypeError("You cannot add 'Golden' to a multi-turn dataset.");
    const goldens = await generate(synthesizer ?? new Synthesizer());
    for (const golden of goldens) this.addGolden(golden);
    return goldens;
  }

  /** Returns the path written. The layout matches Python's `save_as`. */
  async saveAs(options: {
    fileType: DatasetFileType;
    directory: string;
    fileName?: string;
    /** Also write the dataset's test cases, converted to goldens. */
    includeTestCases?: boolean;
  }): Promise<string> {
    const { fileType, directory, fileName, includeTestCases = false } = options;
    if (!VALID_FILE_TYPES.includes(fileType)) {
      throw new Error(
        `Invalid file type. Available file types to save as: ${VALID_FILE_TYPES.join(", ")}`,
      );
    }

    const goldens: GoldenUnion[] = [...this.goldens];
    if (includeTestCases) {
      goldens.push(
        ...(this._multiTurn
          ? convertConvoTestCasesToConvoGoldens(this._conversationalTestCases)
          : convertTestCasesToGoldens(this._llmTestCases)),
      );
    }
    if (goldens.length === 0) {
      throw new Error(
        `No goldens found. Please generate goldens before attempting to save data as ${fileType}`,
      );
    }

    await fs.promises.mkdir(directory, { recursive: true });
    const fullFilePath = path.join(
      directory,
      `${fileName ?? fileTimestamp()}.${fileType}`,
    );

    let contents: string;
    if (fileType === "csv") {
      contents = Papa.unparse({
        fields: this._multiTurn ? MULTI_TURN_COLUMNS : SINGLE_TURN_COLUMNS,
        data: goldens.map((golden) =>
          this._multiTurn
            ? multiTurnCsvRow(golden as ConversationalGolden)
            : singleTurnCsvRow(golden as Golden),
        ),
      });
    } else {
      const records = goldens.map((golden) =>
        this._multiTurn
          ? multiTurnRecord(golden as ConversationalGolden)
          : singleTurnRecord(golden as Golden, fileType),
      );
      contents =
        fileType === "jsonl"
          ? records.map((record) => JSON.stringify(record)).join("\n") + "\n"
          : JSON.stringify(records, null, 4);
    }

    await fs.promises.writeFile(fullFilePath, contents, "utf-8");
    console.log(`Evaluation dataset saved at ${fullFilePath}!`);
    return fullFilePath;
  }

  get evalResults(): TestResult[] {
    return this._evalResults;
  }

  /**
   * Traced/agentic evaluation loop (TS port of Python's `evals_iterator`). Yields
   * each golden; you run your `observe`-wrapped agent in the loop body, and the
   * trace it produces is evaluated with `metrics` (trace-level) plus any metrics
   * attached to spans via `observe`/`updateCurrentSpan`. Results are printed at
   * the end and available via `dataset.evalResults`.
   *
   * @example
   * for await (const golden of dataset.evalsIterator({ metrics: [taskCompletion] })) {
   *   await myAgent(golden.input);
   * }
   */
  evalsIterator(
    options: EvalsIteratorOptions = {},
  ): AsyncGenerator<Goldens[number]> {
    return scopeEachTurn((enter, id) => this.iterateEvals(options, enter, id));
  }

  /**
   * Inside an `evalsIterator()` loop, hand over a call to your agent instead of
   * awaiting it, so the loop moves on to the next golden while it runs. At most
   * `asyncConfig.maxConcurrent` run at once.
   *
   * @example
   * for await (const golden of dataset.evalsIterator({ metrics })) {
   *   dataset.evaluate(myAgent(golden.input));
   * }
   */
  evaluate(task: Promise<unknown>): void {
    const loop = currentGoldenScope()?.iterator;
    const register =
      (loop && this._registerTask.get(loop)) ??
      [...this._registerTask.values()].at(-1);
    if (!register) {
      // Nothing will await it, so don't let it crash the process as well.
      Promise.resolve(task).catch(() => {});
      throw new Error(
        "dataset.evaluate() only works inside a `for await (const golden of dataset.evalsIterator())` loop.",
      );
    }
    register(task);
  }

  private async *iterateEvals(
    options: EvalsIteratorOptions,
    enterGolden: EnterGolden,
    iteratorId: object,
  ): AsyncGenerator<Goldens[number]> {
    const goldens: GoldenUnionArray = this.goldens;
    if (goldens.length === 0)
      throw new Error("Unable to evaluate dataset with no goldens.");
    const hyperparameters = await resolveHyperparameters(
      options.hyperparameters,
    );
    const display = resolveDisplayConfig(options.displayConfig);
    const asyncConfig = resolveAsyncConfig(options.asyncConfig);
    const throttleMs = asyncConfig.throttleValue * 1000;
    const metrics = options.metrics ?? [];
    resolveLocalStoreMode();
    const { verboseMode } = display;
    const originalVerboseMode = metrics.map((m) => m.verboseMode);
    if (verboseMode !== undefined)
      metrics.forEach((m) => (m.verboseMode = verboseMode));

    let multibar: MultiBar | null = null;
    let mainBar: SingleBar | null = null;
    let callbackBar: SingleBar | null = null;
    if (display.showIndicator && goldens.length > 0) {
      multibar = newProgressMultiBar();
      mainBar = multibar.create(goldens.length, 0, {
        label: "Running Component-Level Evals",
      });
      callbackBar = multibar.create(goldens.length, 0, {
        label: `\t⚡ Calling LLM app (with ${goldens.length} goldens)`,
      });
    }

    const captured: CapturedTrace[] = [];
    const unsubscribe = traceManager.addTraceCaptureSink((trace) => {
      const scope = currentGoldenScope();
      // From a loop that runs at the same time, which judges it itself.
      if (
        scope &&
        scope.iterator !== iteratorId &&
        runningLoops.has(scope.iterator)
      )
        return;
      captured.push({
        trace,
        goldenIndex: scope?.iterator === iteratorId ? scope.index : undefined,
      });
    });
    // Tells integrations that spans must be materialised in-process for this run
    // instead of being exported straight to Confident AI.
    const endEvaluation = traceManager.beginEvaluation();
    const evaluated = new Array<EvaluatedGolden | undefined>(goldens.length);
    const startTime = Date.now();

    /** Goldens whose agent call was handed to `evaluate()`. */
    const deferred = new Set<number>();
    const running = new Set<Promise<void>>();
    /** Goldens whose agent call was rejected. */
    const failures = new Set<number>();
    let current = -1;
    const registerTask = (task: Promise<unknown>) => {
      const index = current;
      deferred.add(index);
      const settled: Promise<void> = Promise.resolve(task).then(
        () => {},
        (error) => {
          // One failed call doesn't lose the results of all the others.
          failures.add(index);
          console.warn(`Your agent failed on golden #${index + 1}: ${error}`);
        },
      );
      const tracked = settled.then(() => {
        running.delete(tracked);
        callbackBar?.increment();
      });
      running.add(tracked);
    };
    const evaluateTurn = async (index: number, traces: Trace[]) => {
      const evalBar = multibar?.create(1, 0, {
        label: `     🎯 Evaluating component(s) (#${index + 1})`,
      });
      evaluated[index] = await this.evaluateGolden(goldens[index], traces, {
        metrics,
        errorConfig: options.errorConfig,
        cacheConfig: options.cacheConfig,
        overlaps: deferred.has(index),
        onTotal: (total) => evalBar?.setTotal(Math.max(total, 1)),
        onMetric: () => evalBar?.increment(),
      });
      evalBar?.update(evalBar.getTotal());
      mainBar?.increment();
    };

    // Ambient rather than callback-scoped: the loop body runs in the consumer's
    // async context, which an `AsyncLocalStorage` scope here would not cover.
    const run = beginEvaluationRun(Entrypoint.EVALS_ITERATOR);
    let isDone = false;
    runningLoops.add(iteratorId);
    try {
      for (const [index, golden] of goldens.entries()) {
        recordGolden(golden);
        const start = captured.length;
        current = index;
        enterGolden(index, goldens[index]);
        this._registerTask.set(iteratorId, registerTask);
        yield golden as Goldens[number];
        if (deferred.has(index)) {
          if (throttleMs > 0) await wait(throttleMs);
          while (running.size >= asyncConfig.maxConcurrent)
            await Promise.race(running);
          continue;
        }
        // Resumed: the agent ran in the loop body — evaluate the traces it produced.
        await traceManager.awaitSettled();
        callbackBar?.increment();
        const produced = captured.slice(start);
        await evaluateTurn(
          index,
          (deferred.size === 0
            ? produced
            : produced.filter(({ goldenIndex }) => goldenIndex === index)
          ).map(({ trace }) => trace),
        );
      }

      if (deferred.size > 0) {
        await Promise.all(running);
        await traceManager.awaitSettled();
        const turns = [...deferred].map((index) => ({
          index,
          traces: [] as Trace[],
        }));
        for (const each of captured) {
          const owner = ownerOf(each, goldens, deferred);
          turns.find(({ index }) => index === owner)?.traces.push(each.trace);
        }
        const all = [
          ...metrics,
          ...turns.flatMap(({ traces }) => traces.flatMap(attachedMetrics)),
        ];
        await mapWithConcurrency(
          turns,
          all.every(canCopyMetric) ? asyncConfig.maxConcurrent : 1,
          async ({ index, traces }) => {
            if (failures.has(index)) {
              if (!traces.length) {
                // It failed before it traced anything, but it still failed.
                const golden = goldens[index] as Golden;
                evaluated[index] = {
                  components: [],
                  main: {
                    testCase: new LLMTestCase({
                      ...fieldsFrom(golden),
                      expectedOutput: golden.expectedOutput,
                      context: golden.context,
                    }),
                    metricsData: [],
                    runDuration: 0,
                    failed: true,
                  },
                };
                mainBar?.increment();
                return;
              }
              for (const trace of traces)
                trace.status = TraceSpanStatus.ERRORED;
            }
            await evaluateTurn(index, traces);
          },
          throttleMs,
        );
      }
      isDone = true;
    } catch (error) {
      run.finish(error);
      throw error;
    } finally {
      this._registerTask.delete(iteratorId);
      // The loop ended early. What's still running belongs to this run, so its
      // traces mustn't be exported, or land in whatever is captured next.
      if (!isDone) {
        await Promise.all(running);
        await traceManager.awaitSettled();
      }
      run.finish();
      metrics.forEach((m, i) => (m.verboseMode = originalVerboseMode[i]));
      runningLoops.delete(iteratorId);
      unsubscribe();
      endEvaluation();
      multibar?.stop();
    }
    const allCases: EvaluatedCase[] = [];
    /** Span-level cases for the local report, paired with their golden's case. */
    const componentCases: Array<{ case: EvaluatedCase; parentIndex: number }> =
      [];
    for (const turn of evaluated) {
      if (!turn) continue;
      const parentIndex = allCases.length;
      componentCases.push(
        ...turn.components.map((each) => ({ case: each, parentIndex })),
      );
      if (turn.main) allCases.push(turn.main);
    }
    const runDuration = (Date.now() - startTime) / 1000;
    const goldenResults: TestResult[] = allCases.map((c, i) =>
      buildTestResult(
        i,
        c.testCase,
        c.metricsData,
        c.failed || c.componentFailed,
      ),
    );
    const componentResults: TestResult[] = [];
    for (const { case: c, parentIndex } of componentCases) {
      const result = buildTestResult(
        goldenResults.length + componentResults.length,
        c.testCase,
        c.metricsData,
      );
      if (!isDuplicateOfCase(result, goldenResults[parentIndex])) {
        componentResults.push(result);
      }
    }
    const results: TestResult[] = [...goldenResults, ...componentResults];
    this._evalResults = results;

    const { printResults } = display;
    if (printResults && results.length > 0) {
      printResultsTable(results, {
        truncatePassing: display.truncatePassingCases,
        display: display.displayOption,
      });
      printHyperparametersWarning(hyperparameters);
    }
    if (display.fileOutputDir && display.fileType && results.length > 0) {
      exportReport(
        results,
        display.fileOutputDir,
        display.fileType,
        options.identifier,
      );
    }

    if (joinCommandLineRun(allCases, options.hyperparameters)) return;

    // Post a TestRun to Confident AI (mirrors Python's evals_iterator); silent so
    // we control the wrap-up message below.
    const entries = allCases.map(buildTestCaseEntry);
    const { link, source } = await finishTestRun(entries, runDuration, {
      silent: true,
      identifier: options.identifier,
      hyperparameters,
      resultsFolder: display.resultsFolder,
      resultsSubfolder: display.resultsSubfolder,
    });

    if (printResults && results.length > 0) {
      if (link) {
        console.log(`\n✓ Done 🎉! View results on ${link}`);
      } else {
        const tokenCost = results
          .flatMap((r) => r.metricsData ?? [])
          .reduce((s, m) => s + (m.evaluationCost ?? 0), 0);
        const passed = results.filter((r) => r.success).length;
        printCompletionSummary({
          showLoginPrompt: !allCases.some(
            (c) => c.testCase.expectations != null,
          ),
          runDuration,
          tokenCost,
          passed,
          failed: results.length - passed,
        });
      }
    }
    if (display.inspectAfterRun) await offerInspect(source, entries);
  }

  /** Judge the traces one golden's agent call produced. */
  private async evaluateGolden(
    golden: GoldenUnion,
    traces: Trace[],
    options: {
      metrics: BaseMetric[];
      errorConfig?: ErrorConfig;
      cacheConfig?: CacheConfig;
      /** Whether other goldens are judged at the same time. */
      overlaps: boolean;
      onTotal: (total: number) => void;
      onMetric: () => void;
    },
  ): Promise<EvaluatedGolden> {
    const { metrics } = options;
    const traceGolden = golden as Golden;
    const primary = primaryTraceFor(traces);
    if (golden.expectations?.hasConditions && !primary) {
      throw new Error(
        "Unable to evaluate expectations: no observed trace was captured.",
      );
    }

    for (const trace of traces) {
      // Trace-level metrics judge the turn, so they belong to the reported
      // trace only — attaching them to every trace would score fragments and
      // multiply the metric runs.
      if (metrics.length > 0 && trace === primary)
        trace.metrics = [...(trace.metrics ?? []), ...metrics];
      prepareAttachedMetrics(trace, options.overlaps);
    }
    const goldenFor = (trace: Trace) =>
      trace === primary ? traceGolden : undefined;
    const total = traces.reduce(
      (sum, trace) => sum + countTraceMetrics(trace, goldenFor(trace)),
      0,
    );
    if (
      total === 0 &&
      metrics.length === 0 &&
      primary?.status !== TraceSpanStatus.ERRORED
    )
      validateExpectationCoverage([golden]);
    options.onTotal(total);
    if (!primary)
      console.warn(
        `Nothing was traced for the golden "${traceGolden.input ?? traceGolden.name}", so it has no result. Wrap your agent in observe(), or use an integration.`,
      );

    const components: EvaluatedCase[] = [];
    let componentFailed = false;
    for (const trace of traces) {
      // Run all metrics (span + trace); attaches metricsData to each scope.
      const cases = await evaluateTrace(trace, {
        errorConfig: options.errorConfig,
        cacheConfig: options.cacheConfig,
        onMetric: options.onMetric,
        golden: goldenFor(trace),
      });
      // Span-level results are reported locally only — the posted test run
      // keeps one case per golden, with the per-span scores riding along
      // inside the embedded trace (mirrors Python).
      componentFailed ||= cases.some(
        (c) => !c.isTraceScope && !aggregateSuccess(c.metricsData),
      );
      components.push(
        ...cases.filter((c) => !c.isTraceScope && c.metricsData.length > 0),
      );
    }
    if (!primary) return { components };

    const rootOutput = primary.output ?? primary.rootSpans?.[0]?.output;
    const testCase = new LLMTestCase({
      ...fieldsFrom(traceGolden),
      ...(rootOutput != null && {
        actualOutput: asTestCaseString(rootOutput),
      }),
      expectedOutput: primary.expectedOutput,
      context: primary.context,
      retrievalContext: primary.retrievalContext,
      toolsCalled: asToolCalls(primary.toolsCalled),
      expectedTools: asToolCalls(primary.expectedTools),
    });
    return {
      components,
      main: {
        testCase,
        metricsData: primary.metricsData ?? [],
        componentFailed,
        runDuration: 0,
        failed: primary.status === TraceSpanStatus.ERRORED,
        trace: traceManager.createTraceApi(primary),
      },
    };
  }
}

export interface EvalsIteratorOptions {
  /** Judge each golden's whole trace. */
  metrics?: BaseMetric[];
  asyncConfig?: AsyncConfig;
  errorConfig?: ErrorConfig;
  displayConfig?: DisplayConfig;
  cacheConfig?: CacheConfig;
  identifier?: string;
  hyperparameters?: Hyperparameters;
}

interface CapturedTrace {
  trace: Trace;
  /** The turn whose loop body started it, when that's known. */
  goldenIndex?: number;
}

interface EvaluatedGolden {
  main?: EvaluatedCase;
  components: EvaluatedCase[];
}

/** The fields of a test case that don't depend on what the agent did. */
const fieldsFrom = (golden: Golden) => ({
  expectations: golden.expectations,
  name: golden.name,
  comments: golden.comments,
  metadata: golden.additionalMetadata,
  input: golden.input,
  actualOutput: golden.actualOutput ?? "None",
  // Links the posted run back to the dataset these goldens came from.
  _datasetAlias: golden._datasetAlias,
  _datasetId: golden._datasetId,
  _datasetVersion: golden._datasetVersion,
  _datasetRank: golden._datasetRank,
});

function spansOf(trace: Trace): BaseSpan[] {
  const walk = (span: BaseSpan): BaseSpan[] => [
    span,
    ...(span.children ?? []).flatMap(walk),
  ];
  return trace.rootSpans.flatMap(walk);
}

function attachedMetrics(trace: Trace): BaseMetric[] {
  return [trace, ...spansOf(trace)].flatMap((scope) => scope.metrics ?? []);
}

/**
 * Turn off the metrics' spinners, as the progress bars take their place. With
 * `copy`, the trace gets its own metrics: one attached to a function is shared
 * by every call to it, so calls judged together would mix their results.
 */
function prepareAttachedMetrics(trace: Trace, copy: boolean): void {
  for (const scope of [trace, ...spansOf(trace)]) {
    scope.metrics = scope.metrics?.map((metric) => {
      const own = copy && canCopyMetric(metric) ? copyMetric(metric) : metric;
      own.showIndicator = false;
      return own;
    });
  }
}

/**
 * Which deferred golden a trace belongs to. Its scope says so, unless the trace
 * was closed somewhere that doesn't inherit it, such as a framework's own event
 * bus. A golden with exactly the trace's input is then the better evidence.
 */
function ownerOf(
  { trace, goldenIndex }: CapturedTrace,
  goldens: GoldenUnionArray,
  deferred: Set<number>,
): number | undefined {
  const input = trace.input ?? trace.rootSpans[0]?.input;
  const inputs = [input, ...(Array.isArray(input) ? input : [])];
  const matches = [...deferred].filter((index) => {
    const golden = goldens[index];
    return "input" in golden && inputs.includes(golden.input);
  });
  if (
    goldenIndex !== undefined &&
    (!matches.length || matches.includes(goldenIndex))
  )
    return goldenIndex;
  if (matches.length === 1) return matches[0];
  if (goldenIndex === undefined)
    console.warn(
      "A trace was left out of the evaluation, because it couldn't be matched to a golden. " +
        "Await your agent in the loop instead of passing it to `dataset.evaluate()`.",
    );
  return goldenIndex;
}
