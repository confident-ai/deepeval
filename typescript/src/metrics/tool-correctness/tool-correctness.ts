import { BaseMetric, resolveThreshold } from "@/metrics/base-metrics";
import {
  LLMTestCase,
  SingleTurnParams,
  ToolCallParams,
  ToolCallType,
  ToolCall,
} from "@/test-case";
import { DeepEvalBaseLLM } from "@/models";
import type { DeepEvalBaseSystemOneModel } from "@/models/system-one";
import type { EvalModeName } from "@/config/eval-mode";
import {
  initializeMetricModels,
  generateWithSchema,
  constructVerboseLogs,
  printToolsCalled,
} from "@/metrics/utils";
import {
  formatDecisionReason,
  systemOneScore,
  type SystemOneEvalSpec,
  type SystemOneScoreSpec,
} from "@/metrics/system-one";
import {
  ToolSelectionScoreSchema,
  type ToolSelectionScore,
} from "@/metrics/tool-correctness/schema";
import { type MetricTemplateOverride } from "@/templates/override";
import { prepareMeasure } from "@/metrics/prepare-measure";

const TEMPLATE_CLASS = "ToolCorrectnessMetric";

export type ToolCorrectnessTemplateOverride =
  MetricTemplateOverride<"ToolCorrectnessMetric">;

const TOOL_SELECTION_LEVELS = [
  "Misaligned",
  "Poor selection",
  "Mixed selection",
  "Mostly appropriate",
  "Fully appropriate",
];

/** Order-insensitive deep equality (matches Python `==` on dicts/values). */
function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (a == null || b == null) return a === b;
  if (typeof a !== typeof b) return false;
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((x, i) => deepEqual(x, b[i]));
  }
  if (typeof a === "object" && typeof b === "object") {
    const ka = Object.keys(a as object);
    const kb = Object.keys(b as object);
    if (ka.length !== kb.length) return false;
    return ka.every((k) =>
      deepEqual(
        (a as Record<string, unknown>)[k],
        (b as Record<string, unknown>)[k],
      ),
    );
  }
  return false;
}

function toolCallType(tool: ToolCall): ToolCallType {
  return tool.type ?? ToolCallType.FUNCTION;
}

/** Maximum-weight rectangular assignment using Hungarian potentials. */
function maximumWeightAssignment(weights: number[][]): [number, number][] {
  if (!weights.length || !weights[0].length) return [];
  if (weights.length > weights[0].length) {
    return maximumWeightAssignment(
      weights[0].map((_, column) => weights.map((row) => row[column])),
    ).map(([row, column]) => [column, row]);
  }
  const rows = weights.length;
  const columns = weights[0].length;
  // Distinct row maxima attain the upper bound; avoid cubic matching for
  // common unambiguous or identical calls.
  const available = new Set(Array.from({ length: columns }, (_, i) => i));
  const greedy: [number, number][] = [];
  for (let row = 0; row < rows; row++) {
    let best = -Infinity;
    let column = -1;
    let rowMax = -Infinity;
    for (let j = 0; j < columns; j++) {
      const score = weights[row][j];
      rowMax = Math.max(rowMax, score);
      if (available.has(j) && score > best) {
        best = score;
        column = j;
      }
    }
    if (best !== rowMax) break;
    greedy.push([row, column]);
    available.delete(column);
  }
  if (greedy.length === rows) return greedy;
  const u = Array<number>(rows + 1).fill(0);
  const v = Array<number>(columns + 1).fill(0);
  const matched = Array<number>(columns + 1).fill(0);
  const way = Array<number>(columns + 1).fill(0);
  for (let row = 1; row <= rows; row++) {
    matched[0] = row;
    const minimum = Array<number>(columns + 1).fill(Infinity);
    const used = Array<boolean>(columns + 1).fill(false);
    let column = 0;
    do {
      used[column] = true;
      const current = matched[column];
      let delta = Infinity;
      let nextColumn = 0;
      for (let candidate = 1; candidate <= columns; candidate++) {
        if (used[candidate]) continue;
        const cost =
          1 - weights[current - 1][candidate - 1] - u[current] - v[candidate];
        if (cost < minimum[candidate]) {
          minimum[candidate] = cost;
          way[candidate] = column;
        }
        if (minimum[candidate] < delta) {
          delta = minimum[candidate];
          nextColumn = candidate;
        }
      }
      for (let candidate = 0; candidate <= columns; candidate++) {
        if (used[candidate]) {
          u[matched[candidate]] += delta;
          v[candidate] -= delta;
        } else {
          minimum[candidate] -= delta;
        }
      }
      column = nextColumn;
    } while (matched[column] !== 0);
    while (column !== 0) {
      const previous = way[column];
      matched[column] = matched[previous];
      column = previous;
    }
  }
  const pairs: [number, number][] = [];
  for (let column = 1; column <= columns; column++) {
    if (matched[column] !== 0) pairs.push([matched[column] - 1, column - 1]);
  }
  return pairs;
}

export interface ToolCorrectnessMetricOptions {
  /** If provided (and non-empty), an LLM also judges tool *selection*. */
  availableTools?: ToolCall[];
  threshold?: number | null;
  flaky?: boolean;
  /** Which `ToolCall` fields to compare (input parameters / output). */
  evaluationParams?: ToolCallParams[];
  model?: DeepEvalBaseLLM | string;
  /** The System One model (Jev) used under `hybrid` / `system_one`. */
  systemOneModel?: DeepEvalBaseSystemOneModel | string;
  /** Who decides; defaults to `DEEPEVAL_EVAL_MODE`, then `llm`. */
  evalMode?: EvalModeName;
  includeReason?: boolean;
  strictMode?: boolean;
  verboseMode?: boolean;
  showIndicator?: boolean;
  shouldExactMatch?: boolean;
  shouldConsiderOrdering?: boolean;
  evaluationTemplate?: ToolCorrectnessTemplateOverride;
}

/** The options that decide how tool calls are matched and scored. */
export type ToolCallScoringOptions = Pick<
  ToolCorrectnessMetricOptions,
  "evaluationParams" | "shouldExactMatch" | "shouldConsiderOrdering"
>;

/**
 * Tool Correctness — were the right tools called (vs. `expectedTools`)?
 * Deterministic tool-calling score (exact / ordered / unordered), combined via
 * `min` with an optional LLM tool-*selection* score when `availableTools` is set.
 */
export class ToolCorrectnessMetric extends BaseMetric {
  toolsCalled: ToolCall[] = [];
  expectedTools: ToolCall[] = [];
  private readonly availableTools?: ToolCall[];
  private readonly evaluationParams: ToolCallParams[];
  private readonly shouldExactMatch: boolean;
  private readonly shouldConsiderOrdering: boolean;

  constructor(options: ToolCorrectnessMetricOptions = {}) {
    const strictMode = options.strictMode ?? false;
    super(strictMode ? 1 : resolveThreshold(options.threshold, 0.5), {
      strictMode,
      verboseMode: options.verboseMode,
      includeReason: options.includeReason ?? true,
      showIndicator: options.showIndicator,
      flaky: options.flaky,
      evaluationTemplate: options.evaluationTemplate,
    });
    this.multimodalAware = true;
    this.templateClass = TEMPLATE_CLASS;
    this.requiredParams = [
      SingleTurnParams.INPUT,
      SingleTurnParams.TOOLS_CALLED,
      SingleTurnParams.EXPECTED_TOOLS,
    ];
    this.availableTools = options.availableTools;
    this.evaluationParams = options.evaluationParams ?? [];
    this.shouldExactMatch = options.shouldExactMatch ?? false;
    this.shouldConsiderOrdering = options.shouldConsiderOrdering ?? false;
    initializeMetricModels(this, options);
  }

  async measure(testCase: LLMTestCase): Promise<number> {
    this.error = undefined;
    await this.startProgress();
    try {
      prepareMeasure(this, testCase);

      this.toolsCalled = testCase.toolsCalled ?? [];
      this.expectedTools = testCase.expectedTools ?? [];

      const toolCallingScore = this.calculateScore();
      const toolSelectionScore: ToolSelectionScore =
        this.availableTools && this.availableTools.length > 0
          ? await this.getToolSelectionScore(
              testCase.input,
              testCase.multimodal,
            )
          : {
              score: 1,
              reason:
                "No available tools were provided to assess tool selection criteria",
            };

      const combined = Math.min(toolCallingScore, toolSelectionScore.score);
      this.score = this.applyStrictMode(combined);
      this.reason = this.includeReason
        ? this.constructFinalReason(
            this.generateReason(),
            toolSelectionScore.reason,
          )
        : undefined;
      this.success = this.isSuccessful();

      this.verboseLogs = constructVerboseLogs(this, [
        `Expected Tools:\n${printToolsCalled(this.expectedTools)}`,
        `Tools Called:\n${printToolsCalled(this.toolsCalled)}`,
        `Available Tools:\n${this.availableTools ? printToolsCalled(this.availableTools) : "[]"}`,
        `Tool Selection Score: ${toolSelectionScore.score}`,
        `Tool Selection Reason: ${toolSelectionScore.reason}`,
        `Final Score: ${this.score}\nFinal Reason: ${this.reason}`,
      ]);
      return this.score;
    } finally {
      this.stopProgress();
    }
  }

  private async getToolSelectionScore(
    userInput: string,
    multimodal: boolean,
  ): Promise<ToolSelectionScore> {
    const value = await systemOneScore(
      this,
      this.systemOneToolSelectionSpec(userInput, multimodal),
    );
    if (value !== undefined) {
      return {
        score: value,
        reason: formatDecisionReason(this, "tool selection", value),
      };
    }
    const prompt = this.getPrompt("get_tool_selection_score", {
      user_input: userInput,
      tools_called: printToolsCalled(this.toolsCalled),
      available_tools: printToolsCalled(this.availableTools ?? []),
    });
    return generateWithSchema(this, prompt, ToolSelectionScoreSchema);
  }

  private systemOneToolSelectionSpec(
    userInput: string,
    multimodal: boolean,
  ): SystemOneScoreSpec | undefined {
    if (multimodal) return undefined;
    return {
      instructions: this.getPrompt(
        "_experimental_system_one_tool_selection_score",
      ),
      levels: TOOL_SELECTION_LEVELS,
      state: {
        input: userInput,
        tools_called: this.toolsCalled,
        available_tools: this.availableTools ?? [],
      },
    };
  }

  systemOneEvalSpec(_testCase: LLMTestCase): SystemOneEvalSpec | undefined {
    return undefined;
  }

  static scoreToolCalls(
    toolsCalled: ToolCall[],
    expectedTools: ToolCall[],
    options: ToolCallScoringOptions = {},
  ): { score: number; reason: string } {
    const scorer = ToolCorrectnessMetric.scorer(
      toolsCalled,
      expectedTools,
      options,
    );
    return { score: scorer.calculateScore(), reason: scorer.generateReason() };
  }

  /**
   * How well one call meets one expected tool, from 0 to 1: 0 when the name,
   * type or a compared output differs, otherwise the share of input
   * parameters that match.
   */
  static matchToolCall(
    expected: ToolCall,
    called: ToolCall,
    options: ToolCallScoringOptions = {},
  ): number {
    return ToolCorrectnessMetric.scorer(
      [called],
      [expected],
      options,
    ).matchScore(expected, called);
  }

  /** Indices consumed by the unordered assignment, excluding zero-score pairs. */
  static unorderedMatchedCallIndices(
    toolsCalled: ToolCall[],
    expectedTools: ToolCall[],
    options: ToolCallScoringOptions = {},
  ): Set<number> {
    const scorer = ToolCorrectnessMetric.scorer(
      toolsCalled,
      expectedTools,
      options,
    );
    return new Set(
      [...scorer.matchUnordered()]
        .filter(
          ([i, j]) => scorer.matchScore(expectedTools[i], toolsCalled[j]) > 0,
        )
        .map(([, j]) => j),
    );
  }

  private static scorer(
    toolsCalled: ToolCall[],
    expectedTools: ToolCall[],
    options: ToolCallScoringOptions,
  ): ToolCorrectnessMetric {
    const scorer = Object.create(
      ToolCorrectnessMetric.prototype,
    ) as ToolCorrectnessMetric;
    Object.assign(scorer, {
      toolsCalled,
      expectedTools,
      evaluationParams: options.evaluationParams ?? [],
      shouldExactMatch: options.shouldExactMatch ?? false,
      shouldConsiderOrdering: options.shouldConsiderOrdering ?? false,
      strictMode: false,
      threshold: 0,
    });
    return scorer;
  }

  // --- scoring ---

  private calculateScore(): number {
    let score: number;
    if (this.shouldExactMatch) {
      score = this.calculateExactMatchScore();
    } else if (this.shouldConsiderOrdering) {
      const { weightedLength } = this.computeWeightedLcs();
      if (this.toolsCalled.length === 0 && this.expectedTools.length === 0) {
        score = 1;
      } else if (this.expectedTools.length === 0) {
        score = 0;
      } else {
        score = weightedLength / this.expectedTools.length;
      }
    } else {
      score = this.calculateNonExactMatchScore();
    }
    return this.applyStrictMode(score);
  }

  private matchScore(expected: ToolCall, called: ToolCall): number {
    if (
      expected.name !== called.name ||
      toolCallType(expected) !== toolCallType(called) ||
      !this.outputMatches(expected, called)
    ) {
      return 0;
    }
    return this.inputParametersScore(expected, called);
  }

  private inputParametersScore(expected: ToolCall, called: ToolCall): number {
    if (
      !this.evaluationParams.includes(ToolCallParams.INPUT_PARAMETERS) ||
      expected.inputParameters == null
    ) {
      return 1;
    }
    return this.compareDicts(
      expected.inputParameters,
      called.inputParameters ?? {},
    );
  }

  private outputMatches(expected: ToolCall, called: ToolCall): boolean {
    return (
      !this.evaluationParams.includes(ToolCallParams.OUTPUT) ||
      expected.output == null ||
      deepEqual(expected.output, called.output)
    );
  }

  private calculateExactMatchScore(): number {
    if (this.toolsCalled.length !== this.expectedTools.length) return 0;
    if (this.expectedTools.length === 0) return 1;
    return this.expectedTools.every(
      (expected, i) => this.matchScore(expected, this.toolsCalled[i]) === 1,
    )
      ? 1
      : 0;
  }

  private matchUnordered(): Map<number, number> {
    // Calls of different names have zero weight. Match each name separately,
    // retaining zero-weight same-name pairs for diagnostics.
    const group = (tools: ToolCall[]): Map<string, number[]> => {
      const byName = new Map<string, number[]>();
      tools.forEach((tool, index) => {
        const indices = byName.get(tool.name) ?? [];
        indices.push(index);
        byName.set(tool.name, indices);
      });
      return byName;
    };
    const calledByName = group(this.toolsCalled);
    const pairs = new Map<number, number>();
    for (const [name, expected] of group(this.expectedTools)) {
      const called = calledByName.get(name);
      if (!called) continue;
      const weights = expected.map((i) =>
        called.map((j) =>
          this.matchScore(this.expectedTools[i], this.toolsCalled[j]),
        ),
      );
      for (const [i, j] of maximumWeightAssignment(weights)) {
        pairs.set(expected[i], called[j]);
      }
    }
    return pairs;
  }

  private calculateNonExactMatchScore(): number {
    if (!this.expectedTools.length) return this.toolsCalled.length ? 0 : 1;
    let totalScore = 0;
    for (const [i, j] of this.matchUnordered()) {
      totalScore += this.matchScore(this.expectedTools[i], this.toolsCalled[j]);
    }
    return totalScore / this.expectedTools.length;
  }

  private computeWeightedLcs(): { lcs: ToolCall[]; weightedLength: number } {
    const expected = this.expectedTools;
    const called = this.toolsCalled;
    const m = expected.length;
    const n = called.length;
    const dp: number[][] = Array.from({ length: m + 1 }, () =>
      new Array(n + 1).fill(0),
    );
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        const score = this.matchScore(expected[i - 1], called[j - 1]);
        dp[i][j] = Math.max(
          dp[i - 1][j],
          dp[i][j - 1],
          score > 0 ? dp[i - 1][j - 1] + score : 0,
        );
      }
    }
    let i = m;
    let j = n;
    const lcs: ToolCall[] = [];
    while (i > 0 && j > 0) {
      if (dp[i][j] === dp[i - 1][j]) {
        i -= 1;
      } else if (dp[i][j] === dp[i][j - 1]) {
        j -= 1;
      } else {
        lcs.push(expected[i - 1]);
        i -= 1;
        j -= 1;
      }
    }
    lcs.reverse();
    return { lcs, weightedLength: dp[m][n] };
  }

  private compareDicts(
    d1: Record<string, unknown>,
    d2: Record<string, unknown>,
  ): number {
    if (deepEqual(d1, d2)) return 1;
    if (this.shouldExactMatch) return 0;
    const keys1 = Object.keys(d1);
    const keys2 = Object.keys(d2);
    const matchedKeys = keys1.filter((k) => keys2.includes(k));
    const totalKeys = new Set([...keys1, ...keys2]).size;
    if (totalKeys === 0) return 1;
    let matchScore = 0;
    for (const key of matchedKeys) {
      if (deepEqual(d1[key], d2[key])) {
        matchScore += 1 / totalKeys;
      } else if (
        d1[key] != null &&
        d2[key] != null &&
        typeof d1[key] === "object" &&
        typeof d2[key] === "object" &&
        !Array.isArray(d1[key]) &&
        !Array.isArray(d2[key])
      ) {
        matchScore +=
          this.compareDicts(
            d1[key] as Record<string, unknown>,
            d2[key] as Record<string, unknown>,
          ) / totalKeys;
      }
    }
    return matchScore;
  }

  // --- deterministic tool-calling reason ---

  private getTypeMismatches(): string[] {
    const mismatches: string[] = [];
    for (const expected of this.expectedTools) {
      const called = this.toolsCalled.find(
        (c) =>
          c.name === expected.name &&
          toolCallType(c) !== toolCallType(expected),
      );
      if (called) {
        mismatches.push(
          `${expected.name} (expected ${toolCallType(expected)}, called ${toolCallType(called)})`,
        );
      }
    }
    return mismatches;
  }

  private generateReason(): string {
    const expectedNames = this.expectedTools.map((t) => t.name);
    const calledNames = this.toolsCalled.map((t) => t.name);
    const summary = `expected ${JSON.stringify(expectedNames)}, called ${JSON.stringify(calledNames)}`;

    if (this.shouldExactMatch) {
      const typeMismatches = this.getTypeMismatches();
      const label = this.calculateExactMatchScore()
        ? "Exact match"
        : "Not an exact match";
      const mismatchClause = typeMismatches.length
        ? ` Tool type mismatches: ${JSON.stringify(typeMismatches)}.`
        : "";
      return `${label}: ${summary}.${mismatchClause} See details above.`;
    }
    if (this.calculateScore() === 1) {
      return this.shouldConsiderOrdering
        ? `Correct ordering: all expected tools ${JSON.stringify(expectedNames)} were called in the correct order.`
        : `All expected tools ${JSON.stringify(expectedNames)} were called (order not considered).`;
    }

    const issues = this.issues();
    if (issues.length === 0) issues.push("tools did not fully match");
    const label = this.shouldConsiderOrdering
      ? "Incorrect tool usage"
      : "Incomplete tool usage";
    return `${label}: ${issues.join("; ")}; ${summary}. See more details above.`;
  }

  /** What kept each expected tool from matching, paired with the calls by name. */
  private issues(): string[] {
    const missing: string[] = [];
    const wrongInputs: string[] = [];
    const wrongOutputs: string[] = [];
    const matched: string[] = [];
    const pairs = this.matchUnordered();
    for (const [index, expected] of this.expectedTools.entries()) {
      const calledIndex = pairs.get(index);
      if (calledIndex === undefined) {
        missing.push(expected.name);
        continue;
      }
      const call = this.toolsCalled[calledIndex];
      if (this.inputParametersScore(expected, call) < 1)
        wrongInputs.push(expected.name);
      if (!this.outputMatches(expected, call)) wrongOutputs.push(expected.name);
      if (this.matchScore(expected, call) === 1) matched.push(expected.name);
    }

    const outOfOrder: string[] = [];
    if (this.shouldConsiderOrdering) {
      const inOrder = this.computeWeightedLcs().lcs.map((t) => t.name);
      for (const name of matched) {
        const index = inOrder.indexOf(name);
        if (index >= 0) inOrder.splice(index, 1);
        else outOfOrder.push(name);
      }
    }

    const issues: string[] = [];
    const groups: [string, string[]][] = [
      ["missing tools", missing],
      ["out-of-order tools", outOfOrder],
      ["different input parameters for", wrongInputs],
      ["different output for", wrongOutputs],
      ["tool type mismatches", this.getTypeMismatches()],
    ];
    for (const [label, names] of groups) {
      if (names.length) issues.push(`${label} ${JSON.stringify(names)}`);
    }
    if (this.expectedTools.length === 0 && this.toolsCalled.length > 0) {
      issues.push(
        `no tools were expected, but ${JSON.stringify(this.toolsCalled.map((t) => t.name))} were called`,
      );
    }
    return issues;
  }

  private constructFinalReason(
    toolCallingReason: string,
    toolSelectionReason: string,
  ): string {
    return (
      "[\n" +
      "\t Tool Calling Reason: " +
      toolCallingReason +
      "\n" +
      "\t Tool Selection Reason: " +
      toolSelectionReason +
      "\n" +
      "]\n"
    );
  }

  get name(): string {
    return "Tool Correctness";
  }
}
