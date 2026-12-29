// Mirrors deepeval/evaluate/configs.py: the config objects an evaluation takes.

export interface AsyncConfig {
  /** The most test cases evaluated at once. Defaults to 20. */
  maxConcurrent?: number;
  /** Seconds to wait between starting one test case and the next. */
  throttleValue?: number;
}

/** Which test cases to print at the end of a run. */
export enum TestRunResultDisplay {
  ALL = "all",
  FAILING = "failing",
  PASSING = "passing",
}

export type ReportFileType = "html" | "md";

export interface DisplayConfig {
  showIndicator?: boolean;
  printResults?: boolean;
  /** Overrides each metric's own setting. */
  verboseMode?: boolean;
  /** Only affects what's printed: every test case is still saved and sent. */
  displayOption?: `${TestRunResultDisplay}`;
  /** Truncate (hide) passing cases' detail tables, like Python. */
  truncatePassingCases?: boolean;
  /**
   * Save each run here as `test_run_<YYYYMMDD_HHMMSS>.json`. Takes precedence
   * over `DEEPEVAL_RESULTS_FOLDER`.
   */
  resultsFolder?: string;
  /** A folder inside the results folder to save runs in. */
  resultsSubfolder?: string;
  /** Offer to open the run in `deepeval inspect`, in an interactive terminal. */
  inspectAfterRun?: boolean;
  /** When set, also write the report to this directory as a `fileType` file. */
  fileOutputDir?: string;
  /** Required with `fileOutputDir`. */
  fileType?: ReportFileType;
}

export interface ErrorConfig {
  ignoreErrors?: boolean;
  skipOnMissingParams?: boolean;
}

export interface CacheConfig {
  /** Persist fresh metric results to `.deepeval/.deepeval-cache.json`. */
  writeCache?: boolean;
  /** Reuse cached results for unchanged test cases and metric configs. */
  useCache?: boolean;
}

export const DEFAULT_ASYNC_CONFIG: Required<AsyncConfig> = {
  maxConcurrent: 20,
  throttleValue: 0,
};

export const DEFAULT_DISPLAY_CONFIG = {
  showIndicator: true,
  printResults: true,
  displayOption: TestRunResultDisplay.ALL,
  truncatePassingCases: true,
  inspectAfterRun: true,
} satisfies DisplayConfig;

export const DEFAULT_ERROR_CONFIG: Required<ErrorConfig> = {
  ignoreErrors: false,
  skipOnMissingParams: false,
};

export const DEFAULT_CACHE_CONFIG: Required<CacheConfig> = {
  writeCache: true,
  useCache: false,
};

/** Only the fields that are set, so an explicit `undefined` keeps the default. */
function definedFields<T extends object>(config: T | undefined): Partial<T> {
  return Object.fromEntries(
    Object.entries(config ?? {}).filter(([, value]) => value !== undefined),
  ) as Partial<T>;
}

export function resolveAsyncConfig(
  config?: AsyncConfig,
): Required<AsyncConfig> {
  const resolved = { ...DEFAULT_ASYNC_CONFIG, ...definedFields(config) };
  if (!(resolved.maxConcurrent >= 1)) {
    throw new Error("'maxConcurrent' must be at least 1.");
  }
  if (!(resolved.throttleValue >= 0)) {
    throw new Error("'throttleValue' must be at least 0.");
  }
  return resolved;
}

/** Throws before anything is evaluated, rather than once it's been paid for. */
export function resolveDisplayConfig(
  config?: DisplayConfig,
): DisplayConfig &
  Required<Pick<DisplayConfig, keyof typeof DEFAULT_DISPLAY_CONFIG>> {
  const resolved = { ...DEFAULT_DISPLAY_CONFIG, ...definedFields(config) };
  if (
    resolved.fileOutputDir &&
    resolved.fileType !== "html" &&
    resolved.fileType !== "md"
  ) {
    throw new Error(
      `'fileOutputDir' needs a 'fileType' of "html" or "md", not ${JSON.stringify(resolved.fileType)}.`,
    );
  }
  return resolved;
}
