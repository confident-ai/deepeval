import { ConversationalGolden, Golden } from "@/dataset/golden";

export interface APIDataset {
  overwrite?: boolean;
  version?: string;
  goldens?: Golden[];
  conversationalGoldens?: any[];
}

export interface CreateDatasetHttpResponse {
  link: string;
}

export interface DatasetHttpResponse {
  goldens: Golden[];
  conversationalGoldens: ConversationalGolden[];
  id: string;
  version?: string | null;
}

export interface DatasetVersion {
  id: string;
  version: string;
  createdAt?: string;
}

export interface GetDatasetVersionsResponse {
  versions: DatasetVersion[];
}

export interface CreateDatasetVersionResponse {
  id: string;
  version: string;
}

export interface DatasetSummary {
  id: string;
  alias: string;
  multiTurn: boolean;
}

/** Which dataset a call is about. Defaults to the one that was pulled. */
export interface DatasetTarget {
  alias?: string;
  /** Instead of `alias`. */
  datasetId?: string;
  projectId?: string;
}

/** How a run gets the outputs it evaluates. */
export interface GenerationConfig {
  maxConcurrent?: number;
  /** Seconds to wait for each one. */
  timeout?: number;
  /** How many times to run each golden. */
  numGenerations?: number;
}

export interface RunEvaluationParams extends DatasetTarget {
  /** Its name. Needed unless `traceEvaluatorCollection` is set. */
  evaluatorCollection?: string;
  /** Scores each test case's trace, for a traced voice connection. */
  traceEvaluatorCollection?: string;
  /** The prompt to generate outputs with. */
  promptAlias?: string;
  /** Defaults to the latest commit on the prompt's `main` branch. */
  promptCommit?: string;
  /** The golden field, such as `"Input"`, that fills each prompt variable. */
  variablesMapping?: Record<string, string>;
  /** The AI connection to generate outputs with, instead of a prompt. */
  aiConnectionId?: string;
  /** The voice connection to call. Needs `includeSimulation`. */
  voiceConnectionId?: string;
  /** Simulate a conversation for each multi-turn golden first. */
  includeSimulation?: boolean;
  generationConfig?: GenerationConfig;
  mcpServerIds?: string[];
  /** A label for the test run. */
  identifier?: string;
  /** The dataset version to evaluate. Defaults to the latest. */
  version?: string;
}

export interface DatasetEvaluationRun {
  id: string;
  testCaseCount: number;
}
