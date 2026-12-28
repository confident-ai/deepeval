import {
  Api,
  Endpoints,
  HttpMethods,
  isApiUnreachable,
  type RequestOptions,
} from "@/confident/api";
import { getLogger } from "@/logger";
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
  outputSchemaToJsonSchema,
  generateOutputSchema,
} from "@/prompt/utils";
import {
  ToolMode,
  OutputType,
  ModelSettings,
  PromptMessageType,
  PromptMessageSchema,
  SchemaDefinition,
  SchemaDefinitionSchema,
  ToolData,
  ToolDataSchema,
  NormalizedToolData,
  NormalizedToolDataSchema,
  OutputSchema,
  OutputSchemaSchema,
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

export { ToolMode, OutputType, type ModelSettings, type SchemaDefinition };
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

export class PromptMessage {
  role: string;
  content: string;

  constructor(params: { role: string; content: string }) {
    const validated = PromptMessageSchema.parse(params);
    this.role = validated.role;
    this.content = validated.content;
  }
}

export class Tool {
  private _data: NormalizedToolData;

  constructor(data: ToolData) {
    const validatedInput = ToolDataSchema.parse(data);

    let normalizedSchema: OutputSchema;

    if (
      "fields" in validatedInput.structuredSchema &&
      Array.isArray(validatedInput.structuredSchema.fields)
    ) {
      normalizedSchema = OutputSchemaSchema.parse(
        validatedInput.structuredSchema,
      );
    } else {
      const schemaDef = SchemaDefinitionSchema.parse(
        validatedInput.structuredSchema,
      );
      normalizedSchema = {
        name: schemaDef.name,
        fields: generateOutputSchema(schemaDef.name, schemaDef.fields),
      };
    }

    this._data = NormalizedToolDataSchema.parse({
      id: validatedInput.id,
      name: validatedInput.name,
      description: validatedInput.description,
      mode: validatedInput.mode,
      structuredSchema: normalizedSchema,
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

  public get structuredSchema(): OutputSchema {
    return this._data.structuredSchema;
  }

  public get inputSchema(): Record<string, any> {
    return outputSchemaToJsonSchema(this._data.structuredSchema);
  }

  public toJSON(): NormalizedToolData {
    return this._data;
  }
}

export class Prompt {
  private alias: string;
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
  #refreshSelector: PromptSelector | null = null;
  #stopRefreshing: (() => void) | null = null;

  constructor({
    alias,
    branch,
    confidentApiKey,
  }: {
    alias: string;
    branch?: string;
    confidentApiKey?: string;
  }) {
    if (!alias || typeof alias !== "string") {
      throw new Error("Alias must be a non-empty string");
    }
    this.alias = alias;
    this.branch = branch;
    // Match Python: construct Api only when pull/push (etc.) need it, so
    // Prompt can be used as trace metadata without a Confident API key.
    this.confidentApiKey = confidentApiKey;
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
    const { api, alias } = this;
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
      alias: this.alias,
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
      this.alias,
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
      { alias: this.alias },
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
      { alias: this.alias },
      projectId,
    );

    const validatedResponse = GetVersionsResponseSchema.parse(response);

    const { textVersions, messagesVersions } = validatedResponse.data;
    return textVersions || messagesVersions || [];
  }

  public async push(options?: PushOptions): Promise<any> {
    if (!this.alias || !this.alias.trim()) {
      throw new Error(
        "Prompt alias is not set or is empty. Please set an alias to continue.",
      );
    }

    const validatedOptions = PushOptionsSchema.parse(options);

    const text = validatedOptions?.text || this._textTemplate;
    const messages = validatedOptions?.messages || this._messagesTemplate;
    const interpolationType =
      validatedOptions?.interpolationType ||
      this._interpolationType ||
      "FSTRING";

    const toolsToUse = validatedOptions?.tools
      ? this._normalizeTools(validatedOptions.tools)
      : this._tools;

    if (text && messages) {
      throw new TypeError(
        "Cannot push prompt with both 'text' and 'messages'. Please provide only one.",
      );
    }

    let formattedOutputSchema: OutputSchema | undefined = undefined;
    if (validatedOptions?.outputSchema) {
      if (
        "fields" in validatedOptions.outputSchema &&
        Array.isArray(validatedOptions.outputSchema.fields)
      ) {
        formattedOutputSchema = OutputSchemaSchema.parse(
          validatedOptions.outputSchema,
        );
      } else {
        const schemaDef = SchemaDefinitionSchema.parse(
          validatedOptions.outputSchema,
        );
        formattedOutputSchema = {
          name: schemaDef.name,
          fields: generateOutputSchema(schemaDef.name, schemaDef.fields),
        };
      }
    }

    const body = {
      alias: this.alias,
      text: text || undefined,
      messages: messages || undefined,
      interpolationType: interpolationType,
      modelSettings: validatedOptions?.modelSettings,
      outputType: validatedOptions?.outputType,
      outputSchema: formattedOutputSchema,
      tools: toolsToUse?.map((t) => t.toJSON()) || undefined,
      branch: validatedOptions?.branch || this.branch,
    };

    console.log(`Pushing '${this.alias}' prompt to Confident AI...`);

    const response = await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.PROMPTS_ENDPOINT,
      body,
      undefined,
      undefined,
      undefined,
      validatedOptions?.projectId,
    );

    const validatedResponse = PromptResponseSchema.parse(response);

    const pushedBranch = body.branch || "main";
    this.forgetLatest(pushedBranch, validatedOptions?.projectId);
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
      this._type = text ? "TEXT" : "LIST";
      this._modelSettings = validatedOptions?.modelSettings || null;
      this._outputType = validatedOptions?.outputType || null;
      this._outputSchema = formattedOutputSchema || null;
      this._tools = toolsToUse;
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
    if (!this.alias) {
      throw new Error(
        "Prompt alias is not set. Please set an alias to continue.",
      );
    }

    const response = await this.api.sendRequest(
      HttpMethods.GET,
      Endpoints.PROMPTS_BRANCHES_ENDPOINT,
      undefined,
      undefined,
      undefined,
      { alias: this.alias },
      projectId,
    );

    return response?.data?.branches || [];
  }

  public async createBranch(branch: string, projectId?: string): Promise<void> {
    if (!this.alias) {
      throw new Error(
        "Prompt alias is not set. Please set an alias to continue.",
      );
    }

    const body = { branch };

    await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.PROMPTS_BRANCHES_ENDPOINT,
      body,
      undefined,
      undefined,
      { alias: this.alias },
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
    if (!this.alias) {
      throw new Error(
        "Prompt alias is not set. Please set an alias to continue.",
      );
    }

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
      { alias: this.alias, name: branchToUpdate },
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
    if (!this.alias) {
      throw new Error(
        "Prompt alias is not set. Please set an alias to continue.",
      );
    }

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
      { alias: this.alias, name: branchToDelete },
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
    return this.alias;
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
        this._interpolationType as string,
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
          this._interpolationType as string,
          message.content,
          kwargs,
        );
        interpolatedMessages.push({
          role: message.role,
          content: interpolatedContent,
        });
      }
      return interpolatedMessages;
    } else {
      throw new Error(`Unsupported prompt type: ${this._type}`);
    }
  }
}
