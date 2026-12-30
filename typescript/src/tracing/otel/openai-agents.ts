// The OpenAI Agents SDK turns its tracing off when `NODE_ENV` is `test`, which
// Vitest sets, so its agents would be the only ones not traced in a test run.

/** The parts of the SDK's `TraceProvider` that are used. */
interface AgentsTraceProvider {
  setDisabled(disabled: boolean): void;
  setProcessors(processors: object[]): void;
}

/** Where every copy of the SDK keeps its one provider. */
const PROVIDER = Symbol.for("openai.agents.core.traceProvider");

/**
 * Turn the SDK's tracing on as soon as it's loaded, unless
 * `OPENAI_AGENTS_DISABLE_TRACING` turns it off. `setTracingDisabled(true)` still
 * does as well.
 */
export function traceAgentsInTests(): void {
  const { NODE_ENV, OPENAI_AGENTS_DISABLE_TRACING: disabled } = process.env;
  if (NODE_ENV !== "test" || disabled === "true" || disabled === "1") return;
  const holder = globalThis as { [PROVIDER]?: AgentsTraceProvider };
  let provider = holder[PROVIDER];
  if (provider) return enable(provider);
  Object.defineProperty(holder, PROVIDER, {
    configurable: true,
    get: () => provider,
    set: (created?: AgentsTraceProvider) => {
      provider = created;
      if (created) enable(created);
    },
  });
}

function enable(provider: AgentsTraceProvider): void {
  provider.setDisabled(false);
  const { setProcessors } = provider;
  provider.setProcessors = (processors) => {
    provider.setProcessors = setProcessors;
    provider.setProcessors(
      isSendingToOpenAI()
        ? processors.filter(
            (processor) => processor.constructor.name !== "BatchTraceProcessor",
          )
        : processors,
    );
  };
}

/**
 * Loading the SDK also has it send every trace to OpenAI. Tests didn't, so they
 * shouldn't begin to because deepeval reads the traces.
 */
const isSendingToOpenAI = () =>
  new Error().stack?.includes("setDefaultOpenAITracingExporter") ?? false;
