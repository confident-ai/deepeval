export const CONFIDENT_TRACE_SAMPLE_RATE = "CONFIDENT_TRACE_SAMPLE_RATE";
export const CONFIDENT_TRACE_ENVIRONMENT = "CONFIDENT_TRACE_ENVIRONMENT";
export const CONFIDENT_TRACE_FLUSH = "CONFIDENT_TRACE_FLUSH";
export const CONFIDENT_TRACING_ENABLED = "CONFIDENT_TRACING_ENABLED";
/** `true` installs deepeval's provider as the global OpenTelemetry provider. */
export const DEEPEVAL_GLOBAL_TRACER_PROVIDER =
  "DEEPEVAL_GLOBAL_TRACER_PROVIDER";
export const DEEPEVAL_RUNNING = "DEEPEVAL";
export const DEEPEVAL_RESULTS_DIR = "DEEPEVAL_RESULTS_DIR";
export const DEEPEVAL_OFFICIAL = "DEEPEVAL_OFFICIAL";
export const DEEPEVAL_IDENTIFIER = "DEEPEVAL_IDENTIFIER";
export const DEEPEVAL_TEST_FILE = "DEEPEVAL_TEST_FILE";
export const IGNORE_DEEPEVAL_ERRORS = "IGNORE_DEEPEVAL_ERRORS";
export const SKIP_DEEPEVAL_MISSING_PARAMS = "SKIP_DEEPEVAL_MISSING_PARAMS";
export const DEEPEVAL_VERBOSE_MODE = "DEEPEVAL_VERBOSE_MODE";
export const DEEPEVAL_DISPLAY = "DEEPEVAL_DISPLAY";
export const DEEPEVAL_MAX_CONCURRENT = "DEEPEVAL_MAX_CONCURRENT";
export const DEEPEVAL_REPEAT = "DEEPEVAL_REPEAT";
export const ENABLE_DEEPEVAL_CACHE = "ENABLE_DEEPEVAL_CACHE";
export const DEEPEVAL_RESULTS_FOLDER = "DEEPEVAL_RESULTS_FOLDER";
/** `json` (default) or `sqlite`: backend for finished test runs. */
export const DEEPEVAL_LOCAL_STORE = "DEEPEVAL_LOCAL_STORE";
/** `stable` (default) or `experimental`: feature channel. */
export const DEEPEVAL_MODE = "DEEPEVAL_MODE";
/** `llm` (default), `hybrid` or `system_one`: who decides in a judge metric. */
export const DEEPEVAL_EVAL_MODE = "DEEPEVAL_EVAL_MODE";
/** SQLite store: also keep the full JSON object on test case / trace / span rows. */
export const DEEPEVAL_SQLITE_INCLUDE_ROW_JSON =
  "DEEPEVAL_SQLITE_INCLUDE_ROW_JSON";
export const DEEPEVAL_DISABLE_DOTENV = "DEEPEVAL_DISABLE_DOTENV";
export const APP_ENV = "APP_ENV";
export const ENV_DIR_PATH = "ENV_DIR_PATH";
export const HIDDEN_DIR = process.env.DEEPEVAL_CACHE_FOLDER || ".deepeval";
export const KEY_FILE = ".deepeval";
export const CACHE_FILE = ".deepeval-cache.json";
/** Not Python's `.deepeval-prompt-cache.json`, whose entries differ. */
export const PROMPT_CACHE_FILE = ".deepeval-prompt-cache-ts.json";
export const LATEST_TEST_RUN_FILE = ".latest_test_run.json";
export const HYPERPARAMETERS_FILE = "hyperparameters.json";
