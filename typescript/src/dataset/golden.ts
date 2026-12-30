import {
  Expectations,
  ExpectationsOptions,
  resolveExpectations,
} from "@/dataset/expectations";
import { RetrievedContextData, ToolCall, Turn } from "@/test-case";
import { Persona, resolvePersona } from "@/dataset/persona";

export class Golden {
  expectations?: Expectations;
  id?: string;
  input: string;
  actualOutput?: string;
  expectedOutput?: string;
  context?: string[];
  retrievalContext?: (string | RetrievedContextData)[];
  additionalMetadata?: Record<string, any>;
  comments?: string;
  name?: string;
  toolsCalled?: ToolCall[];
  expectedTools?: ToolCall[];
  tokenCost?: number;
  inputTokenCount?: number;
  outputTokenCount?: number;
  sourceFile?: string;
  sourceFiles?: string[];
  tags?: string[];
  /** The label each classifier should give. Never sent to Confident AI. */
  expectedLabels?: Record<string, string | string[]>;
  customColumnKeyValues?: Record<string, string>;
  _datasetRank?: number;
  _datasetAlias?: string;
  _datasetId?: string;
  _datasetVersion?: string;

  constructor(params: {
    expectations?: Expectations | ExpectationsOptions;
    id?: string;
    input: string;
    actualOutput?: string;
    expectedOutput?: string;
    context?: string[];
    retrievalContext?: (string | RetrievedContextData)[];
    toolsCalled?: ToolCall[];
    expectedTools?: ToolCall[];
    tokenCost?: number;
    inputTokenCount?: number;
    outputTokenCount?: number;
    additionalMetadata?: Record<string, any>;
    sourceFile?: string;
    sourceFiles?: string[];
    tags?: string[];
    expectedLabels?: Record<string, string | string[]>;
    customColumnKeyValues?: Record<string, string>;
    comments?: string;
    name?: string;
    _datasetRank?: number;
    _datasetAlias?: string;
    _datasetId?: string;
    _datasetVersion?: string;
  }) {
    this.expectations = resolveExpectations(params.expectations);
    this.id = params.id;
    this.input = params.input;
    this.actualOutput = params.actualOutput;
    this.expectedOutput = params.expectedOutput;
    this.context = params.context;
    this.retrievalContext = params.retrievalContext;
    this.toolsCalled = params.toolsCalled;
    this.expectedTools = params.expectedTools;
    this.tokenCost = params.tokenCost;
    this.inputTokenCount = params.inputTokenCount;
    this.outputTokenCount = params.outputTokenCount;
    this.additionalMetadata = params.additionalMetadata;
    this.sourceFile = params.sourceFile;
    this.sourceFiles = params.sourceFiles;
    this.tags = params.tags;
    this.expectedLabels = params.expectedLabels;
    this.comments = params.comments;
    this.name = params.name;
    this._datasetRank = params._datasetRank;
    this._datasetAlias = params._datasetAlias;
    this._datasetId = params._datasetId;
    this._datasetVersion = params._datasetVersion;
    this.customColumnKeyValues = params.customColumnKeyValues;
  }
}

export class ConversationalGolden {
  expectations?: Expectations;
  id?: string;
  scenario: string;
  expectedOutcome?: string;
  expectedTools?: ToolCall[];
  persona?: Persona;
  /** @deprecated Use `persona`. Kept in sync with `persona.characteristics`. */
  userDescription?: string;
  context?: string[];
  additionalMetadata?: Record<string, any>;
  comments?: string;
  name?: string;
  sourceFiles?: string[];
  tags?: string[];
  /** The label each classifier should give. Never sent to Confident AI. */
  expectedLabels?: Record<string, string | string[]>;
  customColumnKeyValues?: Record<string, string>;
  turns?: Turn[];
  _datasetRank?: number;
  _datasetAlias?: string;
  _datasetId?: string;
  _datasetVersion?: string;

  constructor(params: {
    expectations?: Expectations | ExpectationsOptions;
    id?: string;
    scenario: string;
    expectedOutcome?: string;
    expectedTools?: ToolCall[];
    persona?: Persona;
    /** @deprecated Use `persona`. */
    userDescription?: string;
    context?: string[];
    additionalMetadata?: Record<string, any>;
    comments?: string;
    name?: string;
    sourceFiles?: string[];
    tags?: string[];
    expectedLabels?: Record<string, string | string[]>;
    customColumnKeyValues?: Record<string, string>;
    turns?: Turn[];
    _datasetRank?: number;
    _datasetAlias?: string;
    _datasetId?: string;
    _datasetVersion?: string;
  }) {
    this.expectations = resolveExpectations(params.expectations);
    this.id = params.id;
    this.scenario = params.scenario;
    this.expectedOutcome = params.expectedOutcome;
    this.expectedTools = params.expectedTools;
    const resolved = resolvePersona(params.persona, params.userDescription);
    this.persona = resolved.persona;
    this.userDescription = resolved.userDescription;
    this.context = params.context;
    this.additionalMetadata = params.additionalMetadata;
    this.comments = params.comments;
    this.name = params.name;
    this.sourceFiles = params.sourceFiles;
    this.tags = params.tags;
    this.expectedLabels = params.expectedLabels;
    this.customColumnKeyValues = params.customColumnKeyValues;
    this.turns = params.turns;
    this._datasetRank = params._datasetRank;
    this._datasetAlias = params._datasetAlias;
    this._datasetId = params._datasetId;
    this._datasetVersion = params._datasetVersion;
  }
}
