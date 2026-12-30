import * as fs from "node:fs";
import * as path from "node:path";
import {
  Api,
  Endpoints,
  HttpMethods,
  isApiUnreachable,
  type RequestOptions,
} from "@/confident/api";
import { callApi, reportSuccess, resolveId } from "@/confident/v2";
import { getLogger } from "@/logger";
import {
  promptActionFrom,
  type PromptAction,
  type PromptActionParams,
  type PromptCommit,
  type PromptCommitTestRunList,
  type PromptCommitTool,
  type PromptDetail,
  type PromptLabel,
  type PromptPullRequest,
  type PromptPullRequestList,
  type PromptSummary,
  type PromptTestRunSource,
  type PullRequestStatus,
  type RawPromptAction,
} from "@/prompt/api";
import { serializeImagesMapping } from "@/test-case/mllm-image";
import {
  dropSavedPrompt,
  dropSavedPrompts,
  keepPromptFresh,
  readSavedPrompt,
  savePrompt,
  startFetch,
  type PromptCacheKey,
  type PromptSelector,
} from "@/prompt/cache";
import {
  interpolateText,
  normalizeOutputSchema,
  outputSchemaToJsonSchema,
  outputSchemaToPushSchema,
  toolSchemaToPushSchema,
} from "@/prompt/utils";
import {
  ModelProvider,
  PromptInterpolationType,
  PromptType,
  ReasoningEffort,
  ToolMode,
  OutputType,
  Verbosity,
  ModelSettings,
  PromptMessageInput,
  PromptMessageType,
  PromptMessageSchema,
  PromptToolCall,
  PromptToolCallInput,
  SchemaDefinition,
  ToolData,
  ToolDataSchema,
  NormalizedToolData,
  NormalizedToolDataSchema,
  OutputSchema,
  PullOptions,
  PullOptionsSchema,
  PushOptions,
  PushOptionsSchema,
  CreateVersionOptions,
  CreateVersionOptionsSchema,
  GetVersionsResponseSchema,
  GetCommitsResponseSchema,
  CreateVersionResponseSchema,
  PromptResponseSchema,
  type PromptBranch,
  type PromptResponse,
} from "@/prompt/types";

export {
  ModelProvider,
  PromptInterpolationType,
  PromptType,
  ReasoningEffort,
  ToolMode,
  OutputType,
  Verbosity,
  type ModelSettings,
  type SchemaDefinition,
  type PromptMessageInput,
  type PromptMessageType,
  type PromptToolCall,
  type PromptToolCallInput,
};
export { outputSchemaToJsonSchema };
export {
  PromptActionTrigger,
  PromptTestRunSource,
  PullRequestStatus,
  type PromptAction,
  type PromptActionParams,
  type PromptCommit,
  type PromptCommitTestRun,
  type PromptCommitTestRunList,
  type PromptDetail,
  type PromptLabel,
  type PromptPullRequest,
  type PromptPullRequestList,
  type PromptPullRequestSummary,
  type PromptSummary,
} from "@/prompt/api";

const logger = getLogger("deepeval.prompt");
const DEFAULT_REFRESH_SECONDS = 60;
const MAIN_BRANCH = "main";
/** The next refresh is the retry. */
const BACKGROUND_REQUEST: RequestOptions = {
  maxAttempts: 1,
  timeoutMs: 10_000,
};

async function requestPrompt(
  api: Api,
  alias: string,
  selector: PromptSelector,
  projectId?: string,
  requestOptions?: RequestOptions,
): Promise<PromptResponse> {
  let endpoint: Endpoints;
  let params: { branch?: string } | undefined;
  const urlParams: Record<string, string> = { alias };

  if (selector.by === "label") {
    endpoint = Endpoints.PROMPTS_LABEL_ENDPOINT;
    urlParams.label = selector.label;
  } else if (selector.by === "version") {
    endpoint = Endpoints.PROMPTS_VERSION_ID_ENDPOINT;
    urlParams.version = selector.version;
  } else {
    endpoint = Endpoints.PROMPTS_COMMIT_HASH_ENDPOINT;
    urlParams.hash = selector.by === "commit" ? selector.hash : "latest";
    params = { branch: selector.branch };
  }

  const response = await api.sendRequest(
    HttpMethods.GET,
    endpoint,
    undefined,
    params,
    undefined,
    urlParams,
    projectId,
    requestOptions,
  );
  return PromptResponseSchema.parse(response);
}

function resolvePrompt(
  api: Api,
  alias: string,
  projectId?: string,
): Promise<string> {
  return resolveId(api, {
    endpoint: Endpoints.V2_PROMPTS_ENDPOINT,
    key: "prompts",
    field: "alias",
    value: alias,
    resource: "prompt",
    projectId,
  });
}

/** The list of messages a prompt file holds, or null when it's a text prompt. */
function messagesIn(
  content: string,
  messagesKey?: string,
): PromptMessageType[] | null {
  let data: unknown;
  try {
    data = JSON.parse(content);
  } catch {
    return null;
  }
  let messages = data;
  if (data !== null && typeof data === "object" && !Array.isArray(data)) {
    if (messagesKey === undefined)
      throw new Error("'messagesKey' must be given if the file is an object");
    messages = (data as Record<string, unknown>)[messagesKey];
    if (messages === undefined)
      throw new Error(`The file has no '${messagesKey}' key.`);
  }
  const parsed = PromptMessageSchema.array().safeParse(messages);
  return parsed.success ? parsed.data : null;
}

export class PromptMessage implements PromptMessageType {
  role: string;
  content: string;
  /** What an assistant message calls, in the OpenAI chat format. */
  tool_calls?: PromptToolCall[];
  /** On a `tool` message, the id of the tool call it answers. */
  tool_call_id?: string;

  constructor(params: PromptMessageInput) {
    const validated = PromptMessageSchema.parse(params);
    this.role = validated.role;
    this.content = validated.content;
    this.tool_calls = validated.tool_calls;
    this.tool_call_id = validated.tool_call_id;
  }
}

export class Tool {
  private _data: NormalizedToolData;

  constructor(data: ToolData) {
    const { description, structuredSchema, ...rest } =
      ToolDataSchema.parse(data);
    this._data = NormalizedToolDataSchema.parse({
      ...rest,
      description: description ?? "",
      structuredSchema: normalizeOutputSchema(structuredSchema),
    });
  }

  public get id(): string {
    return this._data.id;
  }

  public get name(): string {
    return this._data.name;
  }

  public get description(): string | null | undefined {
    return this._data.description;
  }

  public get mode(): ToolMode {
    return this._data.mode;
  }

  public get version(): string | null | undefined {
    return this._data.version;
  }

  public get structuredSchema(): OutputSchema {
    return this._data.structuredSchema;
  }

  public get inputSchema(): Record<string, any> {
    return outputSchemaToJsonSchema(this._data.structuredSchema);
  }

  public toJSON(): NormalizedToolData {
    return this._data;
  }

  /**
   * @internal Known by its name and never by its `id`, which can be made up
   * here and would be taken for an existing tool's.
   */
  public toPushInput(): Record<string, unknown> {
    return {
      name: this.name,
      description: this.description,
      mode: this.mode,
      version: this.version ?? undefined,
      schema: toolSchemaToPushSchema(this._data.structuredSchema),
    };
  }
}

export interface PromptParams {
  alias?: string;
  /** The branch to push to and pull from. Defaults to `main`. */
  branch?: string;
  confidentApiKey?: string;
  /** For a text prompt written in code. */
  textTemplate?: string;
  /** For a messages prompt written in code. */
  messagesTemplate?: PromptMessageInput[];
  modelSettings?: ModelSettings;
  outputType?: OutputType;
  outputSchema?: OutputSchema | SchemaDefinition;
  interpolationType?: string;
}

/** Which project a call is for, when it isn't the API key's own. */
interface ProjectOption {
  projectId?: string;
}

/** Where a pull found a commit, and the tools it had. */
interface PulledCommit extends ProjectOption {
  api: Api;
  alias: string;
  hash: string;
  /** By id, as JSON to notice changes. */
  tools: Map<string, string>;
}

/** For a tool that's pushed with another `Prompt` than the one it came with. */
const pulledWith = new WeakMap<Tool, PulledCommit>();

interface PageOptions extends ProjectOption {
  page?: number;
  pageSize?: number;
}

export class Prompt {
  public alias: string | undefined;
  private confidentApiKey: string | undefined;
  private _api: Api | null = null;

  // Class variables to store prompt data
  public hash: string = "latest";
  public branch: string | undefined;
  private _version: string | null = null;
  private _label: string | null = null;
  private _textTemplate: string | null = null;
  private _messagesTemplate: PromptMessageType[] | null = null;
  private _promptVersionId: string | null = null;
  private _type: string | null = null;
  private _interpolationType: string | null = null;
  private _tools: Tool[] | null = null;
  private _modelSettings: ModelSettings | null = null;
  private _outputType: OutputType | null = null;
  private _outputSchema: OutputSchema | null = null;
  /** The last commit pulled. This can be pushed as another prompt since. */
  #pulled: PulledCommit | null = null;
  /** Whether what this holds is a commit on Confident AI. */
  #synced = false;
  /** What a background fetch gets, while one is wanted. */
  #refreshing: {
    /** Changing `alias` doesn't change which prompt is fetched. */
    alias: string;
    selector: PromptSelector;
    seconds: number;
    projectId?: string;
    stop: () => void;
  } | null = null;

  constructor(params: PromptParams = {}) {
    const { alias, textTemplate, messagesTemplate, outputSchema } = params;
    if (alias !== undefined && (!alias || typeof alias !== "string")) {
      throw new Error("Alias must be a non-empty string");
    }
    if (textTemplate != null && messagesTemplate != null) {
      throw new TypeError(
        "Cannot create a Prompt with both 'textTemplate' and 'messagesTemplate'. Please provide only one.",
      );
    }
    this.alias = alias;
    this.branch = params.branch;
    // Match Python: construct Api only when pull/push (etc.) need it, so
    // Prompt can be used as trace metadata without a Confident API key.
    this.confidentApiKey = params.confidentApiKey;
    if (textTemplate != null || messagesTemplate != null)
      this.setTemplate(textTemplate ?? null, messagesTemplate ?? null);
    this._interpolationType = params.interpolationType ?? "FSTRING";
    this._modelSettings = params.modelSettings ?? null;
    this._outputSchema = outputSchema
      ? normalizeOutputSchema(outputSchema)
      : null;
    this._outputType =
      params.outputType ?? (outputSchema ? OutputType.SCHEMA : null);
  }

  private setTemplate(
    text: string | null,
    messages: PromptMessageInput[] | null,
  ): void {
    this._textTemplate = text;
    this._messagesTemplate =
      messages?.map((message) => PromptMessageSchema.parse(message)) ?? null;
    this._type = messages ? "LIST" : "TEXT";
  }

  private requireAlias(): string {
    if (!this.alias?.trim()) {
      throw new Error(
        "Prompt alias is not set or is empty. Please set an alias to continue.",
      );
    }
    return this.alias;
  }

  /** @internal Whether there's enough to push. */
  public get canPush(): boolean {
    const hasContent =
      this._textTemplate != null || !!this._messagesTemplate?.length;
    return !!this.alias?.trim() && hasContent;
  }

  /** @internal Whether a test run can refer to it by its hash. */
  public get isSynced(): boolean {
    return this.#synced;
  }

  private get api(): Api {
    if (!this._api) {
      this._api = new Api(this.confidentApiKey);
    }
    return this._api;
  }

  private _normalizeTools(toolsInput?: ToolData[] | Tool[]): Tool[] | null {
    if (!toolsInput || !Array.isArray(toolsInput)) {
      return null;
    }

    return toolsInput.map((t) => {
      if (t instanceof Tool) {
        return t;
      } else {
        return new Tool(t);
      }
    });
  }

  public async pull(options?: PullOptions): Promise<any> {
    const validatedOptions = PullOptionsSchema.parse(options);
    const refresh = validatedOptions?.refresh ?? DEFAULT_REFRESH_SECONDS;
    const defaultToCache = validatedOptions?.defaultToCache ?? true;
    const fallbackToCache = validatedOptions?.fallbackToCache ?? true;
    const writeToCache =
      refresh > 0 || (validatedOptions?.writeToCache ?? true);
    const projectId = validatedOptions?.projectId;

    const selector = this.pullSelector(validatedOptions);
    const key = this.cacheKey(selector, projectId);

    let pulled = defaultToCache ? readSavedPrompt(key) : undefined;
    if (!pulled) {
      const started = startFetch();
      try {
        const response = await requestPrompt(
          this.api,
          key.alias,
          selector,
          projectId,
        );
        pulled = { fetchedAt: Date.now(), response };
        // A fetch that started later can have finished first.
        if (writeToCache && !savePrompt(key, response, started))
          pulled = readSavedPrompt(key) ?? pulled;
      } catch (error) {
        // An error the API returned, such as a deleted label, isn't hidden.
        pulled =
          fallbackToCache && isApiUnreachable(error)
            ? readSavedPrompt(key)
            : undefined;
        if (!pulled) throw error;
        logger.warning(
          `Could not reach Confident AI to pull prompt '${key.alias}', so the ` +
            `copy saved at ${new Date(pulled.fetchedAt).toISOString()} is used: ${error}`,
        );
      }
    }

    this.stopRefreshing();
    this.applyPulled(pulled.response, key.alias, selector, projectId);
    if (refresh > 0)
      this.startRefreshing(selector, refresh, pulled.fetchedAt, projectId);

    return pulled.response;
  }

  private pullSelector(options?: PullOptions): PromptSelector {
    if (options?.label) return { by: "label", label: options.label };
    if (options?.version) return { by: "version", version: options.version };
    const branch = options?.branch || this.branch;
    if (options?.hash && options.hash !== "latest")
      return { by: "commit", hash: options.hash, branch };
    return { by: "latest", branch: branch || MAIN_BRANCH };
  }

  private cacheKey(
    selector: PromptSelector,
    projectId?: string,
  ): PromptCacheKey {
    return { ...this.savedCopies(projectId), selector };
  }

  /** @internal Called with each copy a background fetch returns. */
  public applyRefreshedPrompt(response: PromptResponse): void {
    if (!this.#refreshing) return;
    const { alias, selector, projectId } = this.#refreshing;
    this.applyPulled(response, alias, selector, projectId);
  }

  private startRefreshing(
    selector: PromptSelector,
    seconds: number,
    fetchedAt: number,
    projectId?: string,
  ): void {
    const key = this.cacheKey(selector, projectId);
    // Kept free of `this`: background fetches must not keep a `Prompt` alive.
    const { api } = this;
    const stop = keepPromptFresh(key, this, {
      refreshSeconds: seconds,
      fetchedAt,
      fetchPrompt: () =>
        requestPrompt(api, key.alias, selector, projectId, BACKGROUND_REQUEST),
    });
    this.#refreshing = {
      alias: key.alias,
      selector,
      seconds,
      projectId,
      stop,
    };
  }

  /** Whether this keeps up with the latest commit on this prompt's `branch`. */
  private isRefreshing(branch: string, projectId?: string): boolean {
    const { alias, selector, projectId: refreshed } = this.#refreshing ?? {};
    return (
      alias === this.alias &&
      selector?.by === "latest" &&
      selector.branch === branch &&
      refreshed === projectId
    );
  }

  /** Go on refreshing, but from another branch, or this prompt's new alias. */
  private restartRefreshing(change: { branch?: string } = {}): void {
    const refreshing = this.#refreshing;
    this.stopRefreshing();
    if (!refreshing) return;
    const { selector, seconds, projectId } = refreshing;
    this.startRefreshing(
      change.branch === undefined
        ? selector
        : { by: "latest", branch: change.branch },
      seconds,
      Date.now(),
      projectId,
    );
  }

  private stopRefreshing(): void {
    this.#refreshing?.stop();
    this.#refreshing = null;
  }

  /** The branch has changed, so its saved latest commit is out of date. */
  private forgetLatest(branch: string | undefined, projectId?: string): void {
    dropSavedPrompt(
      this.cacheKey({ by: "latest", branch: branch || MAIN_BRANCH }, projectId),
    );
  }

  private applyPulled(
    response: PromptResponse,
    alias: string,
    selector: PromptSelector,
    projectId?: string,
  ): void {
    const { data } = response;
    const isSameCommit = this.#synced && !!data.hash && data.hash === this.hash;
    this.#synced = true;
    this.hash =
      data.hash || (selector.by === "commit" ? selector.hash : "latest");
    // Only a pull by version or label returns it, and a commit keeps its version.
    this._version =
      data.version ||
      (selector.by === "version" ? selector.version : null) ||
      (isSameCommit ? this._version : null);
    this._label =
      data.label || (selector.by === "label" ? selector.label : null);
    this._textTemplate = data.text || null;
    this._messagesTemplate = data.messages || null;
    this._promptVersionId = data.promptVersionId || null;
    this._type = data.type || null;
    this._interpolationType = data.interpolationType || null;
    this._modelSettings = data.modelSettings || null;
    this._outputType = data.outputType || null;
    this._outputSchema = data.outputSchema || null;
    this._tools = data.tools?.map((tool) => new Tool(tool)) ?? null;
    const pulled: PulledCommit = {
      api: this.api,
      alias,
      projectId,
      hash: this.hash,
      tools: new Map(
        this._tools?.map((tool) => [tool.id, JSON.stringify(tool)]),
      ),
    };
    this.#pulled = pulled;
    this._tools?.forEach((tool) => pulledWith.set(tool, pulled));
  }

  /**
   * A pull leaves out part of a tool's schema, such as `enum`, so pushing back
   * what it returned would change the tool for every prompt that uses it. One
   * that wasn't changed is sent as the version the pulled commit has instead, or
   * in full to another project, which doesn't have that version.
   */
  private async toolInputs(
    tools: Tool[],
    projectId?: string,
  ): Promise<Record<string, unknown>[]> {
    const scope = this.api.projectFingerprint(projectId);
    const fetched = new Map<
      PulledCommit,
      Promise<Map<string, PromptCommitTool>>
    >();
    return Promise.all(
      tools.map(async (tool) => {
        const pulled = [this.#pulled, pulledWith.get(tool)].find(
          (commit) => commit?.tools.get(tool.id) === JSON.stringify(tool),
        );
        if (!pulled) return tool.toPushInput();
        if (!fetched.has(pulled)) fetched.set(pulled, this.toolsOf(pulled));
        const original = (await fetched.get(pulled))?.get(tool.id);
        if (!original) return tool.toPushInput();
        const { id, version, name, description, mode, schema } = original;
        return pulled.api.projectFingerprint(pulled.projectId) === scope
          ? { id, version }
          : { name, description, mode, schema };
      }),
    );
  }

  /** Read from where it was pulled, which needn't be where this is pushed. */
  private async toolsOf({
    api,
    alias,
    hash,
    projectId,
  }: PulledCommit): Promise<Map<string, PromptCommitTool>> {
    const { data } = await callApi<{ tools?: PromptCommitTool[] }>(api, {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_PROMPT_COMMIT_ENDPOINT,
      path: { promptId: await resolvePrompt(api, alias, projectId), hash },
      projectId,
    });
    return new Map(data.tools?.map((tool) => [tool.id, tool]));
  }

  /** Returns the new version, such as `00.00.02`. */
  public async createVersion(options?: CreateVersionOptions): Promise<string> {
    const validatedOptions = CreateVersionOptionsSchema.parse(options);
    const commitHash =
      validatedOptions?.hash ||
      validatedOptions?.commit ||
      this.hash ||
      "latest";

    const response = await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.PROMPTS_VERSIONS_ENDPOINT,
      { hash: commitHash },
      undefined,
      undefined,
      { alias: this.requireAlias() },
      validatedOptions?.projectId,
    );

    const validatedResponse = CreateVersionResponseSchema.parse(response);

    // A saved copy, of whichever branch, says its commit has no version.
    dropSavedPrompts(this.savedCopies(validatedOptions?.projectId));
    const { version, hash } = validatedResponse.data;
    // Releasing another commit doesn't change which one this holds.
    const hasContent = this._textTemplate != null || !!this._messagesTemplate;
    if (!hasContent || this.hash === hash) {
      this._version = version;
      this.hash = hash;
    }
    console.log(`✅ Version ${version} created successfully!`);
    return version;
  }

  public async getCommits(branch?: string, projectId?: string): Promise<any[]> {
    const params = branch ? { branch } : undefined;
    const response = await this.api.sendRequest(
      HttpMethods.GET,
      Endpoints.PROMPTS_COMMITS_ENDPOINT,
      undefined,
      params,
      undefined,
      { alias: this.requireAlias() },
      projectId,
    );

    const validatedResponse = GetCommitsResponseSchema.parse(response);

    return validatedResponse.data.commits || [];
  }

  public async getVersions(projectId?: string): Promise<any> {
    const response = await this.api.sendRequest(
      HttpMethods.GET,
      Endpoints.PROMPTS_VERSIONS_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { alias: this.requireAlias() },
      projectId,
    );

    const validatedResponse = GetVersionsResponseSchema.parse(response);

    const { textVersions, messagesVersions } = validatedResponse.data;
    return textVersions || messagesVersions || [];
  }

  /**
   * Save a new commit. Anything left out keeps what the prompt already has, so
   * pulling a prompt and pushing it back with new text loses nothing.
   */
  public async push(options?: PushOptions): Promise<any> {
    const alias = this.requireAlias();
    const pushed = PushOptionsSchema.parse(options) ?? {};

    const text = pushed.text ?? this._textTemplate;
    const messages = pushed.messages ?? this._messagesTemplate;
    if (text != null && messages != null) {
      throw new TypeError(
        "Cannot push prompt with both 'text' and 'messages'. Please provide only one.",
      );
    }
    if (text == null && !messages?.length) {
      throw new TypeError(
        "Cannot push a prompt with no 'text' or 'messages'. Please provide one of them.",
      );
    }

    const interpolationType =
      pushed.interpolationType || this._interpolationType || "FSTRING";
    const modelSettings = pushed.modelSettings ?? this._modelSettings;
    // Not `pushed.tools`, whose tools are copies that weren't pulled.
    const tools = this._normalizeTools(options?.tools) ?? this._tools;
    // The API takes any schema to mean the output type is `SCHEMA`, so one the
    // prompt already had isn't sent along with another type.
    const requestedType = pushed.outputType ?? this._outputType;
    const outputSchema = pushed.outputSchema
      ? normalizeOutputSchema(pushed.outputSchema)
      : requestedType === OutputType.SCHEMA
        ? this._outputSchema
        : null;
    const outputType = pushed.outputSchema ? OutputType.SCHEMA : requestedType;

    const body = {
      alias,
      text: text ?? undefined,
      messages: messages ?? undefined,
      interpolationType,
      modelSettings: modelSettings ?? undefined,
      outputType: outputType ?? undefined,
      outputSchema: outputSchema
        ? outputSchemaToPushSchema(outputSchema)
        : undefined,
      tools: tools && (await this.toolInputs(tools, pushed.projectId)),
      branch: pushed.branch || this.branch,
      commitMessage: pushed.commitMessage || undefined,
      imagesMapping: serializeImagesMapping([
        text,
        ...(messages ?? []).map(({ content }) => content),
      ]),
    };

    console.log(`Pushing '${this.alias}' prompt to Confident AI...`);

    const response = await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.V2_PROMPTS_ENDPOINT,
      body,
      undefined,
      undefined,
      undefined,
      pushed.projectId,
    );

    const validatedResponse = PromptResponseSchema.parse(response);

    const pushedBranch = body.branch || MAIN_BRANCH;
    this.forgetLatest(pushedBranch, pushed.projectId);
    // Otherwise a refresh would replace what was just pushed with the label,
    // version or other branch this `Prompt` was pulled from.
    if (!this.isRefreshing(pushedBranch, pushed.projectId)) {
      this.stopRefreshing();
    }

    if (validatedResponse.data) {
      this.hash = validatedResponse.data.hash || "latest";
      this._textTemplate = text;
      this._messagesTemplate = messages;
      this._interpolationType = interpolationType;
      this._type = messages ? "LIST" : "TEXT";
      this._modelSettings = modelSettings;
      this._outputType = outputType;
      this._outputSchema = outputSchema;
      this._tools = tools;
      // The new commit isn't released, so it has neither.
      this._version = null;
      this._label = null;
      this.#synced = true;
    }

    const link = validatedResponse.link;
    if (link) {
      console.log(
        `✅ Prompt successfully pushed to Confident AI! View at: ${link}`,
      );
    }

    return validatedResponse;
  }

  /** @deprecated Use `push()`, which this calls. Versions can't be changed. */
  public async update(options?: PushOptions): Promise<any> {
    console.warn(
      "'update()' is deprecated: an existing version can't be changed, so this saves a new commit. Use 'push()' instead.",
    );
    return this.push(options);
  }

  // ==========================================
  // Branching Methods
  // ==========================================

  public async getBranches(
    projectId?: string,
  ): Promise<{ id: string; name: string }[]> {
    const response = await this.api.sendRequest(
      HttpMethods.GET,
      Endpoints.PROMPTS_BRANCHES_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { alias: this.requireAlias() },
      projectId,
    );

    return response?.data?.branches || [];
  }

  public async createBranch(branch: string, projectId?: string): Promise<void> {
    const body = { branch };

    await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.PROMPTS_BRANCHES_ENDPOINT,
      body,
      undefined,
      undefined,
      { alias: this.requireAlias() },
      projectId,
    );

    this.branch = branch;

    console.log(`✅ Prompt branch '${branch}' successfully created!`);
  }

  public async updateBranch(
    name: string,
    branch?: string,
    projectId?: string,
  ): Promise<void> {
    const branchToUpdate = branch || this.branch;
    if (branchToUpdate === MAIN_BRANCH || !branchToUpdate) {
      throw new Error(
        "Cannot update the name of the main branch or unspecified branch. Please pass a branch which is not 'main'.",
      );
    }

    const body = { name };

    await this.api.sendRequest(
      HttpMethods.PUT,
      Endpoints.PROMPTS_BRANCH_ENDPOINT,
      body,
      undefined,
      undefined,
      { alias: this.requireAlias(), name: branchToUpdate },
      projectId,
    );

    this.forgetLatest(branchToUpdate, projectId);
    this.forgetLatest(name, projectId);
    if (this.isRefreshing(branchToUpdate, projectId))
      this.restartRefreshing({ branch: name });
    if (branchToUpdate === this.branch) {
      this.branch = name;
    }

    console.log(
      `✅ Successfully renamed branch '${branchToUpdate}' to '${name}'.`,
    );
  }

  public async deleteBranch(
    branch?: string,
    projectId?: string,
  ): Promise<void> {
    const branchToDelete = branch || this.branch;
    if (branchToDelete === MAIN_BRANCH || !branchToDelete) {
      throw new Error(
        "Cannot delete the main branch or unspecified branch. Please pass a branch which is not 'main'.",
      );
    }

    await this.api.sendRequest(
      HttpMethods.DELETE,
      Endpoints.PROMPTS_BRANCH_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { alias: this.requireAlias(), name: branchToDelete },
      projectId,
    );

    this.forgetLatest(branchToDelete, projectId);
    if (this.isRefreshing(branchToDelete, projectId))
      this.restartRefreshing({ branch: MAIN_BRANCH });
    if (branchToDelete === this.branch) {
      this.branch = MAIN_BRANCH;
    }

    console.log(`✅ Successfully deleted branch '${branchToDelete}'.`);
  }

  /**
   * Merge a branch into `main` without a pull request. The merge commit's
   * message defaults to one that names the branch.
   */
  public async mergeBranch(
    branch: string,
    { message, projectId }: { message?: string } & ProjectOption = {},
  ): Promise<PromptCommit> {
    const promptId = await this.resolvePromptId(projectId);
    const branchId = await this.resolveBranchId(promptId, branch, projectId);
    const { data, link } = await callApi<PromptCommit>(this.api, {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_PROMPT_BRANCH_MERGE_ENDPOINT,
      path: { promptId, branchId },
      body: { message },
      projectId,
    });
    this.forgetLatest(MAIN_BRANCH, projectId);
    reportSuccess(`Branch '${branch}' successfully merged into main!`, link);
    return data;
  }

  // ==========================================
  // The prompt itself, its labels and its test runs
  // ==========================================

  /** Every prompt in your project. */
  public static async list({
    confidentApiKey,
    projectId,
  }: { confidentApiKey?: string } & ProjectOption = {}): Promise<
    PromptSummary[]
  > {
    const { data } = await callApi<{ prompts: PromptSummary[] }>(
      new Api(confidentApiKey),
      {
        method: HttpMethods.GET,
        endpoint: Endpoints.V2_PROMPTS_ENDPOINT,
        projectId,
      },
    );
    return data.prompts;
  }

  /**
   * Read the prompt from a `.txt` or `.json` file, and take the file's name as
   * its alias. A JSON file is a list of messages, or an object that has one
   * under `messagesKey`. Any other JSON is the text of a text prompt.
   */
  public async load(
    filePath: string,
    { messagesKey }: { messagesKey?: string } = {},
  ): Promise<string | PromptMessageType[]> {
    const extension = path.extname(filePath);
    if (extension !== ".json" && extension !== ".txt")
      throw new Error("Only .json and .txt files are supported");
    const content = await fs.promises.readFile(filePath, "utf-8");
    const messages = messagesIn(content, messagesKey);

    // A refresh would replace what was just loaded.
    this.stopRefreshing();
    this.alias = path.basename(filePath).split(".")[0];
    this.setTemplate(messages ? null : content, messages);
    this.forgetCommit();
    return messages ?? content;
  }

  /** Code that pulls the prompt by its old alias stops working. */
  public async rename(
    newAlias: string,
    { projectId }: ProjectOption = {},
  ): Promise<PromptDetail> {
    const { data, link } = await callApi<PromptDetail>(this.api, {
      method: HttpMethods.PUT,
      endpoint: Endpoints.V2_PROMPT_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId) },
      body: { alias: newAlias },
      projectId,
    });
    const previousAlias = this.requireAlias();
    this.forgetAll(projectId);
    this.alias = newAlias;
    if (this.#pulled?.alias === previousAlias) this.#pulled.alias = newAlias;
    if (this.#refreshing?.alias === previousAlias) this.restartRefreshing();
    reportSuccess(
      `Prompt successfully renamed from '${previousAlias}' to '${newAlias}'!`,
      link,
    );
    return data;
  }

  /** Delete the prompt from Confident AI, which can't be undone. */
  public async delete({ projectId }: ProjectOption = {}): Promise<void> {
    await callApi(this.api, {
      method: HttpMethods.DELETE,
      endpoint: Endpoints.V2_PROMPT_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId) },
      projectId,
    });
    this.stopRefreshing();
    this.forgetAll(projectId);
    this.forgetCommit();
    // Its commits can't be read anymore.
    if (this.#pulled?.alias === this.alias) this.#pulled?.tools.clear();
    reportSuccess(`Prompt '${this.alias}' successfully deleted!`);
  }

  public async listLabels({ projectId }: ProjectOption = {}): Promise<
    PromptLabel[]
  > {
    const { data } = await callApi<{ labels: PromptLabel[] }>(this.api, {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_PROMPT_LABELS_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId) },
      projectId,
    });
    return data.labels;
  }

  /** Add a label to a version, or move it there from another version. */
  public async setLabel(
    label: string,
    version: string,
    { projectId }: ProjectOption = {},
  ): Promise<PromptLabel> {
    const { data, link } = await callApi<PromptLabel>(this.api, {
      method: HttpMethods.PUT,
      endpoint: Endpoints.V2_PROMPT_LABEL_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), label },
      body: { version },
      projectId,
    });
    dropSavedPrompt(this.cacheKey({ by: "label", label }, projectId));
    reportSuccess(`Label '${label}' now points at version ${version}!`, link);
    return data;
  }

  /** The version it pointed at stays, but pulls by the label stop working. */
  public async deleteLabel(
    label: string,
    { projectId }: ProjectOption = {},
  ): Promise<PromptLabel> {
    const { data } = await callApi<PromptLabel>(this.api, {
      method: HttpMethods.DELETE,
      endpoint: Endpoints.V2_PROMPT_LABEL_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), label },
      projectId,
    });
    const refreshed = this.#refreshing?.selector;
    if (refreshed?.by === "label" && refreshed.label === label)
      this.stopRefreshing();
    dropSavedPrompt(this.cacheKey({ by: "label", label }, projectId));
    reportSuccess(`Label '${label}' successfully deleted!`);
    return data;
  }

  /** The test runs that evaluated one commit. */
  public async listCommitTestRuns(
    hash: string,
    {
      projectId,
      ...query
    }: { source?: PromptTestRunSource } & PageOptions = {},
  ): Promise<PromptCommitTestRunList> {
    const { data } = await callApi<PromptCommitTestRunList>(this.api, {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_PROMPT_COMMIT_TEST_RUNS_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), hash },
      query,
      projectId,
    });
    return data;
  }

  // ==========================================
  // Pull requests
  // ==========================================

  public async listPullRequests({
    sourceBranch,
    projectId,
    ...query
  }: {
    status?: PullRequestStatus;
    /** Only the ones from this branch. */
    sourceBranch?: string;
    /** Only the ones with this in their title. */
    searchTerm?: string;
  } & PageOptions = {}): Promise<PromptPullRequestList> {
    const promptId = await this.resolvePromptId(projectId);
    const { data } = await callApi<PromptPullRequestList>(this.api, {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_PROMPT_PULL_REQUESTS_ENDPOINT,
      path: { promptId },
      query: {
        ...query,
        sourceBranchId:
          sourceBranch === undefined
            ? undefined
            : await this.resolveBranchId(promptId, sourceBranch, projectId),
      },
      projectId,
    });
    return data;
  }

  /** Returns the pull request's id. */
  public async createPullRequest({
    title,
    sourceBranch,
    targetBranch = MAIN_BRANCH,
    description,
    projectId,
  }: {
    title: string;
    sourceBranch: string;
    /** Defaults to `main`. */
    targetBranch?: string;
    description?: string;
  } & ProjectOption): Promise<string> {
    const promptId = await this.resolvePromptId(projectId);
    const { data, link } = await callApi<{ id: string }>(this.api, {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_PROMPT_PULL_REQUESTS_ENDPOINT,
      path: { promptId },
      body: {
        title,
        description,
        sourceBranchId: await this.resolveBranchId(
          promptId,
          sourceBranch,
          projectId,
        ),
        targetBranchId: await this.resolveBranchId(
          promptId,
          targetBranch,
          projectId,
        ),
      },
      projectId,
    });
    reportSuccess("Pull request successfully opened!", link);
    return data.id;
  }

  public async getPullRequest(
    pullRequestId: string,
    { projectId }: ProjectOption = {},
  ): Promise<PromptPullRequest> {
    const { data } = await callApi<PromptPullRequest>(this.api, {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_PROMPT_PULL_REQUEST_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), pullRequestId },
      projectId,
    });
    return data;
  }

  /** The title is always needed. A `null` description clears it. */
  public async updatePullRequest(
    pullRequestId: string,
    {
      projectId,
      ...body
    }: { title: string; description?: string | null } & ProjectOption,
  ): Promise<PromptPullRequest> {
    const { data, link } = await callApi<PromptPullRequest>(this.api, {
      method: HttpMethods.PUT,
      endpoint: Endpoints.V2_PROMPT_PULL_REQUEST_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), pullRequestId },
      body,
      projectId,
    });
    reportSuccess("Pull request successfully updated!", link);
    return data;
  }

  /** Close a pull request without merging it. */
  public async closePullRequest(
    pullRequestId: string,
    { projectId }: ProjectOption = {},
  ): Promise<void> {
    await callApi(this.api, {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_PROMPT_PULL_REQUEST_CLOSE_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), pullRequestId },
      projectId,
    });
    reportSuccess("Pull request successfully closed!");
  }

  /** Merge a pull request into its target branch. */
  public async mergePullRequest(
    pullRequestId: string,
    { projectId }: ProjectOption = {},
  ): Promise<PromptCommit> {
    const { data, link } = await callApi<PromptCommit>(this.api, {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_PROMPT_PULL_REQUEST_MERGE_ENDPOINT,
      path: { promptId: await this.resolvePromptId(projectId), pullRequestId },
      projectId,
    });
    // The response doesn't say which branch it was merged into.
    dropSavedPrompts(this.savedCopies(projectId), "latest");
    reportSuccess("Pull request successfully merged!", link);
    return data;
  }

  // ==========================================
  // Prompt actions
  // ==========================================

  public async listActions({ projectId }: ProjectOption = {}): Promise<
    PromptAction[]
  > {
    const promptId = await this.resolvePromptId(projectId);
    return this.fetchActions(promptId, projectId);
  }

  /** Test the prompt on a dataset whenever it changes. Returns the action's id. */
  public async createAction({
    triggers,
    enabled,
    projectId,
    ...evalTask
  }: PromptActionParams & ProjectOption): Promise<string> {
    const promptId = await this.resolvePromptId(projectId);
    const { data, link } = await callApi<{ id: string }>(this.api, {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_PROMPT_ACTIONS_ENDPOINT,
      path: { promptId },
      body: {
        trigger: triggers,
        evalTask: await this.evalTaskBody(evalTask, projectId),
        enabled,
      },
      projectId,
    });
    reportSuccess("Prompt action successfully created!", link);
    return data.id;
  }

  /**
   * What's left out stays as it is. Pass `null` to clear the `dataset`,
   * `evaluatorCollection` or `variableMapping`.
   */
  public async updateAction(
    actionId: string,
    {
      triggers,
      enabled,
      projectId,
      ...evalTask
    }: Partial<PromptActionParams> & ProjectOption,
  ): Promise<PromptAction> {
    const promptId = await this.resolvePromptId(projectId);
    let evalTaskBody: Record<string, unknown> | undefined;
    if (Object.values(evalTask).some((value) => value !== undefined)) {
      // The API needs the name with any change to the rest.
      const name =
        evalTask.name ??
        (await this.findAction(promptId, actionId, projectId)).name;
      evalTaskBody = await this.evalTaskBody({ ...evalTask, name }, projectId);
    }
    const { data, link } = await callApi<RawPromptAction>(this.api, {
      method: HttpMethods.PUT,
      endpoint: Endpoints.V2_PROMPT_ACTION_ENDPOINT,
      path: { promptId, promptActionId: actionId },
      body: { trigger: triggers, evalTask: evalTaskBody, enabled },
      projectId,
    });
    reportSuccess("Prompt action successfully updated!", link);
    return promptActionFrom(data);
  }

  public async deleteAction(
    actionId: string,
    { projectId }: ProjectOption = {},
  ): Promise<void> {
    await callApi(this.api, {
      method: HttpMethods.DELETE,
      endpoint: Endpoints.V2_PROMPT_ACTION_ENDPOINT,
      path: {
        promptId: await this.resolvePromptId(projectId),
        promptActionId: actionId,
      },
      projectId,
    });
    reportSuccess("Prompt action successfully deleted!");
  }

  private async fetchActions(
    promptId: string,
    projectId?: string,
  ): Promise<PromptAction[]> {
    const { data } = await callApi<{ promptActions: RawPromptAction[] }>(
      this.api,
      {
        method: HttpMethods.GET,
        endpoint: Endpoints.V2_PROMPT_ACTIONS_ENDPOINT,
        path: { promptId },
        projectId,
      },
    );
    return data.promptActions.map(promptActionFrom);
  }

  private async findAction(
    promptId: string,
    actionId: string,
    projectId?: string,
  ): Promise<PromptAction> {
    const actions = await this.fetchActions(promptId, projectId);
    const action = actions.find(({ id }) => id === actionId);
    if (!action)
      throw new Error(
        `No prompt action '${actionId}' exists on prompt '${this.alias}'.`,
      );
    return action;
  }

  private async evalTaskBody(
    {
      name,
      dataset,
      evaluatorCollection,
      variableMapping,
    }: Omit<PromptActionParams, "triggers" | "enabled">,
    projectId?: string,
  ): Promise<Record<string, unknown>> {
    return {
      name,
      datasetId:
        dataset == null
          ? dataset
          : await resolveId(this.api, {
              endpoint: Endpoints.V2_DATASETS_ENDPOINT,
              key: "datasets",
              field: "alias",
              value: dataset,
              resource: "dataset",
              projectId,
            }),
      evaluatorCollectionId:
        evaluatorCollection == null
          ? evaluatorCollection
          : await resolveId(this.api, {
              endpoint: Endpoints.V2_EVALUATOR_COLLECTIONS_ENDPOINT,
              key: "evaluatorCollections",
              field: "name",
              value: evaluatorCollection,
              resource: "evaluator collection",
              projectId,
            }),
      variableMapping,
    };
  }

  private async resolvePromptId(projectId?: string): Promise<string> {
    return resolvePrompt(this.api, this.requireAlias(), projectId);
  }

  private async resolveBranchId(
    promptId: string,
    branch: string,
    projectId?: string,
  ): Promise<string> {
    const { data } = await callApi<{ branches: PromptBranch[] }>(this.api, {
      method: HttpMethods.GET,
      endpoint: Endpoints.V2_PROMPT_BRANCHES_ENDPOINT,
      path: { promptId },
      projectId,
    });
    const match = data.branches.find(({ name }) => name === branch);
    if (!match)
      throw new Error(
        `No branch '${branch}' exists on prompt '${this.alias}'.`,
      );
    return match.id;
  }

  private savedCopies(projectId?: string) {
    return {
      scope: this.api.projectFingerprint(projectId),
      alias: this.requireAlias(),
    };
  }

  private forgetAll(projectId?: string): void {
    dropSavedPrompts(this.savedCopies(projectId));
  }

  /** What this holds is no longer a commit on Confident AI. */
  private forgetCommit(): void {
    this.hash = "latest";
    this._version = null;
    this._label = null;
    this._promptVersionId = null;
    this.#synced = false;
  }

  // Getter methods for accessing the private variables

  public get version(): string | null {
    return this._version;
  }

  public set version(version: string) {
    this._version = version;
  }

  public get textTemplate(): string | null {
    return this._textTemplate;
  }

  public get messagesTemplate(): PromptMessageType[] | null {
    return this._messagesTemplate;
  }

  public get promptVersionId(): string | null {
    return this._promptVersionId;
  }

  public get type(): string | null {
    return this._type;
  }

  public get interpolationType(): string | null {
    return this._interpolationType;
  }

  public get tools(): Tool[] | null {
    return this._tools;
  }

  public get modelSettings(): ModelSettings | null {
    return this._modelSettings;
  }

  public get outputType(): OutputType | null {
    return this._outputType;
  }

  public get outputSchema(): OutputSchema | null {
    return this._outputSchema;
  }

  public get label(): string | null {
    return this._label;
  }

  public set label(label: string) {
    this._label = label;
  }

  public get _alias(): string | null {
    return this.alias ?? null;
  }

  /**
   * Fill in the prompt's variables, throwing for one that's missing. A text
   * prompt gives a string and a messages prompt a list, which can't be known
   * from the types, so say which with `interpolate<string>()`.
   */
  public interpolate<
    T extends string | PromptMessageType[] = string | PromptMessageType[],
  >(kwargs?: { [key: string]: any }): T {
    return this.interpolateTemplate(kwargs) as T;
  }

  private interpolateTemplate(kwargs?: {
    [key: string]: any;
  }): string | PromptMessageType[] {
    kwargs = kwargs || {};
    if (this._type === "TEXT") {
      if (this._textTemplate === null) {
        throw new TypeError(
          "Unable to interpolate empty prompt template. Please pull a prompt from Confident AI or set template manually to continue.",
        );
      }
      return interpolateText(
        this._interpolationType ?? "FSTRING",
        this._textTemplate,
        kwargs,
      );
    } else if (this._type === "LIST") {
      if (this._messagesTemplate === null) {
        throw new TypeError(
          "Unable to interpolate empty prompt template messages. Please pull a prompt from Confident AI or set template manually to continue.",
        );
      }
      const interpolatedMessages: PromptMessageType[] = [];
      for (const message of this._messagesTemplate) {
        const interpolatedContent = interpolateText(
          this._interpolationType ?? "FSTRING",
          message.content,
          kwargs,
        );
        interpolatedMessages.push({
          ...structuredClone(message),
          content: interpolatedContent,
        });
      }
      return interpolatedMessages;
    } else {
      throw new Error(`Unsupported prompt type: ${this._type}`);
    }
  }
}
