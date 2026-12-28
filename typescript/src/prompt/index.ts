import {
  Api,
  Endpoints,
  HttpMethods,
  isApiUnreachable,
  type RequestOptions,
} from "@/confident/api";
import { getLogger } from "@/logger";
import { serializeImagesMapping } from "@/test-case/mllm-image";
import {
  dropSavedPrompt,
  keepPromptFresh,
  promptGeneration,
  readSavedPrompt,
  savePrompt,
  type PromptCacheKey,
  type PromptSelector,
} from "@/prompt/cache";
import {
  interpolateText,
  normalizeOutputSchema,
  outputSchemaToJsonSchema,
  outputSchemaToPushSchema,
} from "@/prompt/utils";
import {
  ToolMode,
  OutputType,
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
  type PromptResponse,
} from "@/prompt/types";

export {
  ToolMode,
  OutputType,
  type ModelSettings,
  type SchemaDefinition,
  type PromptMessageInput,
  type PromptMessageType,
  type PromptToolCall,
  type PromptToolCallInput,
};
export { outputSchemaToJsonSchema };

const logger = getLogger("deepeval.prompt");
const DEFAULT_REFRESH_SECONDS = 60;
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
  let endpoint: string;
  let params: { branch?: string } | undefined;

  if (selector.by === "label") {
    endpoint = Endpoints.PROMPTS_LABEL_ENDPOINT.replace(
      ":label",
      selector.label,
    );
  } else if (selector.by === "version") {
    endpoint = Endpoints.PROMPTS_VERSION_ID_ENDPOINT.replace(
      ":version",
      selector.version,
    );
  } else {
    endpoint = Endpoints.PROMPTS_COMMIT_HASH_ENDPOINT.replace(
      ":hash",
      selector.by === "commit" ? selector.hash : "latest",
    );
    params = { branch: selector.branch };
  }

  const response = await api.sendRequest(
    HttpMethods.GET,
    endpoint.replace(":alias", alias),
    undefined,
    params,
    undefined,
    undefined,
    projectId,
    requestOptions,
  );
  return PromptResponseSchema.parse(response);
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
      schema: this.inputSchema,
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
  /** Whether what this holds is a commit on Confident AI. */
  #synced = false;
  #refreshSelector: PromptSelector | null = null;
  #stopRefreshing: (() => void) | null = null;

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
    const projectId = validatedOptions?.projectId;

    const selector = this.pullSelector(validatedOptions);
    const key = this.cacheKey(selector, projectId);
    // Kept free of `this`: background fetches must not keep a `Prompt` alive.
    const { api } = this;
    const alias = this.requireAlias();
    const fetchPrompt = (requestOptions?: RequestOptions) =>
      requestPrompt(api, alias, selector, projectId, requestOptions);

    let pulled = defaultToCache ? readSavedPrompt(key) : undefined;
    if (!pulled) {
      const generation = promptGeneration(key);
      try {
        const response = await fetchPrompt();
        savePrompt(key, response, generation);
        pulled = { fetchedAt: Date.now(), response };
      } catch (error) {
        // An error the API returned, such as a deleted label, isn't hidden.
        pulled = isApiUnreachable(error) ? readSavedPrompt(key) : undefined;
        if (!pulled) throw error;
        logger.warning(
          `Could not reach Confident AI to pull prompt '${alias}', so the ` +
            `copy saved at ${new Date(pulled.fetchedAt).toISOString()} is used: ${error}`,
        );
      }
    }

    this.stopRefreshing();
    this.applyPulled(pulled.response, selector);
    if (refresh > 0) {
      this.#refreshSelector = selector;
      this.#stopRefreshing = keepPromptFresh(key, this, {
        refreshSeconds: refresh,
        fetchedAt: pulled.fetchedAt,
        fetchPrompt: () => fetchPrompt(BACKGROUND_REQUEST),
      });
    }

    return pulled.response;
  }

  private pullSelector(options?: PullOptions): PromptSelector {
    if (options?.label) return { by: "label", label: options.label };
    if (options?.version) return { by: "version", version: options.version };
    const branch = options?.branch || this.branch;
    if (options?.hash && options.hash !== "latest")
      return { by: "commit", hash: options.hash, branch };
    return { by: "latest", branch: branch || "main" };
  }

  private cacheKey(
    selector: PromptSelector,
    projectId?: string,
  ): PromptCacheKey {
    return {
      scope: this.api.projectFingerprint(projectId),
      alias: this.requireAlias(),
      selector,
    };
  }

  /** @internal Called with each copy a background fetch returns. */
  public applyRefreshedPrompt(response: PromptResponse): void {
    if (this.#refreshSelector)
      this.applyPulled(response, this.#refreshSelector);
  }

  private stopRefreshing(): void {
    this.#stopRefreshing?.();
    this.#stopRefreshing = null;
    this.#refreshSelector = null;
  }

  /** The branch has changed, so its saved latest commit is out of date. */
  private forgetLatest(branch: string | undefined, projectId?: string): void {
    dropSavedPrompt(
      this.cacheKey({ by: "latest", branch: branch || "main" }, projectId),
    );
  }

  private applyPulled(
    response: PromptResponse,
    selector: PromptSelector,
  ): void {
    const { data } = response;
    this.#synced = true;
    this.hash =
      data.hash || (selector.by === "commit" ? selector.hash : "latest");
    this._version =
      data.version || (selector.by === "version" ? selector.version : null);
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
  }

  public async createVersion(options?: CreateVersionOptions): Promise<any> {
    const validatedOptions = CreateVersionOptionsSchema.parse(options);
    const commitHash =
      validatedOptions?.hash ||
      validatedOptions?.commit ||
      this.hash ||
      "latest";

    // Use the release endpoint
    const endpoint = Endpoints.PROMPTS_VERSIONS_ENDPOINT.replace(
      ":alias",
      this.requireAlias(),
    );

    const body = {
      hash: commitHash,
    };

    const response = await this.api.sendRequest(
      HttpMethods.POST,
      endpoint,
      body,
      undefined,
      undefined,
      undefined,
      validatedOptions?.projectId,
    );

    const validatedResponse = CreateVersionResponseSchema.parse(response);

    // The saved copy says its commit has no version.
    this.forgetLatest(this.branch, validatedOptions?.projectId);
    if (validatedResponse.data.version) {
      this._version = validatedResponse.data.version;
      this.hash = validatedResponse.data.hash;
      console.log(
        `✅ Version ${validatedResponse.data.version} created successfully!`,
      );
    }

    return validatedResponse;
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
    const tools = this._normalizeTools(pushed.tools) ?? this._tools;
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
      tools: tools?.map((tool) => tool.toPushInput()),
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

    const pushedBranch = body.branch || "main";
    this.forgetLatest(pushedBranch, pushed.projectId);
    // Otherwise a refresh would replace what was just pushed with the label,
    // version or other branch this `Prompt` was pulled from.
    if (
      this.#refreshSelector?.by !== "latest" ||
      this.#refreshSelector.branch !== pushedBranch
    ) {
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
    if (branchToUpdate === "main" || !branchToUpdate) {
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
    if (branchToDelete === "main" || !branchToDelete) {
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
    if (branchToDelete === this.branch) {
      this.branch = "main";
    }

    console.log(`✅ Successfully deleted branch '${branchToDelete}'.`);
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
