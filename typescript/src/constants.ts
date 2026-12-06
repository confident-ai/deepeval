export const CONFIDENT_TRACE_SAMPLE_RATE = "CONFIDENT_TRACE_SAMPLE_RATE";
export const CONFIDENT_TRACE_ENVIRONMENT = "CONFIDENT_TRACE_ENVIRONMENT";
export const CONFIDENT_TRACE_FLUSH = "CONFIDENT_TRACE_FLUSH";
export const CONFIDENT_TRACING_ENABLED = "CONFIDENT_TRACING_ENABLED";
/** `true` installs bencheval's provider as the global OpenTelemetry provider. */
export const BENCHEVAL_GLOBAL_TRACER_PROVIDER =
  "BENCHEVAL_GLOBAL_TRACER_PROVIDER";
export const BENCHEVAL_RUNNING = "BENCHEVAL";
export const BENCHEVAL_RESULTS_DIR = "BENCHEVAL_RESULTS_DIR";
export const BENCHEVAL_OFFICIAL = "BENCHEVAL_OFFICIAL";
export const BENCHEVAL_IDENTIFIER = "BENCHEVAL_IDENTIFIER";
export const IGNORE_BENCHEVAL_ERRORS = "IGNORE_BENCHEVAL_ERRORS";
export const SKIP_BENCHEVAL_MISSING_PARAMS = "SKIP_BENCHEVAL_MISSING_PARAMS";
export const BENCHEVAL_VERBOSE_MODE = "BENCHEVAL_VERBOSE_MODE";
export const BENCHEVAL_DISPLAY = "BENCHEVAL_DISPLAY";
export const BENCHEVAL_MAX_CONCURRENT = "BENCHEVAL_MAX_CONCURRENT";
export const ENABLE_BENCHEVAL_CACHE = "ENABLE_BENCHEVAL_CACHE";
export const BENCHEVAL_RESULTS_FOLDER = "BENCHEVAL_RESULTS_FOLDER";
/** `json` (default) or `sqlite`: backend for finished test runs. */
export const BENCHEVAL_LOCAL_STORE = "BENCHEVAL_LOCAL_STORE";
/** `stable` (default) or `experimental`: feature channel. */
export const BENCHEVAL_MODE = "BENCHEVAL_MODE";
/** `llm` (default), `hybrid` or `system_one`: who decides in a judge metric. */
export const BENCHEVAL_EVAL_MODE = "BENCHEVAL_EVAL_MODE";
/** SQLite store: also keep the full JSON object on test case / trace / span rows. */
export const BENCHEVAL_SQLITE_INCLUDE_ROW_JSON =
  "BENCHEVAL_SQLITE_INCLUDE_ROW_JSON";
export const BENCHEVAL_DISABLE_DOTENV = "BENCHEVAL_DISABLE_DOTENV";
export const APP_ENV = "APP_ENV";
export const ENV_DIR_PATH = "ENV_DIR_PATH";
export const HIDDEN_DIR = process.env.BENCHEVAL_CACHE_FOLDER || ".bencheval";
export const KEY_FILE = ".bencheval";
export const CACHE_FILE = ".bencheval-cache.json";
export const LATEST_TEST_RUN_FILE = ".latest_test_run.json";
export const HYPERPARAMETERS_FILE = "hyperparameters.json";
