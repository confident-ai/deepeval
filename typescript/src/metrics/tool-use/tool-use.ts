import { BaseConversationalMetric } from "@/metrics/base-conversational-metric";
import { resolveThreshold } from "@/metrics/base-metrics";
import {
  ConversationalTestCase,
  MultiTurnParams,
  Turn,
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
  parseQuestions,
  runSystemOneEval,
  systemOneScore,
  type SystemOneEvalSpec,
  type SystemOneScoreSpec,
} from "@/metrics/system-one";
import { getUnitInteractions } from "@/metrics/conversational-utils";
import {
  ToolSelectionScoreSchema,
  ArgumentCorrectnessScoreSchema,
  ReasonSchema,
  type ToolSelectionScore,
  type ArgumentCorrectnessScore,
  type UserInputAndTools,
} from "@/metrics/tool-use/schema";
import { type MetricTemplateOverride } from "@/templates/override";
import { prepareMeasure } from "@/metrics/prepare-measure";

const TEMPLATE_CLASS = "ToolUseMetric";

export type ToolUseTemplateOverride = MetricTemplateOverride<"ToolUseMetric">;

const TOOL_SELECTION_LEVELS = [
  "Irrelevant or unjustified",
  "Poor selection",
  "Mixed selection",
  "Mostly correct",
  "Perfectly matched",
];

const ARGUMENT_CORRECTNESS_LEVELS = [
  "Nonsensical or unrelated",
  "Poor arguments",
  "Partially correct",
  "Mostly correct",
  "Fully correct",
];

export interface ToolUseMetricOptions {
  /** The tools the agent had access to. Required. */
  availableTools: ToolCall[];
  threshold?: number | null;
  flaky?: boolean;
  model?: DeepEvalBaseLLM | string;
  /** The System One model (Jev) used under `hybrid` / `system_one`. */
  systemOneModel?: DeepEvalBaseSystemOneModel | string;
  /** Who decides; defaults to `DEEPEVAL_EVAL_MODE`, then `llm`. */
  evalMode?: EvalModeName;
  includeReason?: boolean;
  strictMode?: boolean;
  verboseMode?: boolean;
  showIndicator?: boolean;
  evaluationTemplate?: ToolUseTemplateOverride;
}

/**
 * Tool Use — across the conversation, did the agent select the right tools and
 * pass correct arguments? Per interaction, score tool selection and argument
 * correctness; final score = min(mean tool-selection, mean argument-correctness).
 * **Higher is better**. Requires `availableTools`.
 */
export class ToolUseMetric extends BaseConversationalMetric {
  private readonly availableTools: ToolCall[];

  constructor(options: ToolUseMetricOptions) {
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
    this.requiredParams = [MultiTurnParams.ROLE, MultiTurnParams.CONTENT];
    this.availableTools = options.availableTools;
    initializeMetricModels(this, options);
  }

  async measure(testCase: ConversationalTestCase): Promise<number> {
    this.error = undefined;
    await this.startProgress();
    try {
      prepareMeasure(this, testCase);
      if (await runSystemOneEval(this, testCase)) return this.score as number;

      const userInputAndTools = this.getUserInputAndTurns(
        getUnitInteractions(testCase.turns),
      );
      const toolSelectionScores = await Promise.all(
        userInputAndTools.map((u) => this.getToolSelectionScore(u)),
      );
      const argumentCorrectnessScores = await Promise.all(
        userInputAndTools
          .filter((u) => u.tools_used)
          .map((u) => this.getArgumentCorrectnessScore(u)),
      );

      this.score = this.calculateScore(
        toolSelectionScores,
        argumentCorrectnessScores,
      );
      this.success = this.isSuccessful();
      const reasons = [await this.generateFinalReason(toolSelectionScores)];
      if (argumentCorrectnessScores.length > 0) {
        reasons.push(await this.generateFinalReason(argumentCorrectnessScores));
      }
      this.reason = reasons.join("\n");

      this.verboseLogs = constructVerboseLogs(this, [
        `Tool Selection Scores: ${toolSelectionScores.map((s) => s.score).join(", ")}`,
        `Argument Correctness Scores: ${argumentCorrectnessScores.map((s) => s.score).join(", ")}`,
        `Final Score: ${this.score}\nFinal Reason: ${this.reason}`,
      ]);
      return this.score;
    } finally {
      this.stopProgress();
    }
  }

  private getUserInputAndTurns(
    unitInteractions: Turn[][],
  ): UserInputAndTools[] {
    const availableTools = printToolsCalled(this.availableTools);
    const result: UserInputAndTools[] = [];
    for (const interaction of unitInteractions) {
      if (interaction.length < 2) continue;
      let userMessages = "";
      for (const turn of interaction) {
        if (turn.role === "user") userMessages += `${turn.content} \n`;
        else break;
      }
      let assistantMessages = "";
      const toolsCalled: ToolCall[] = [];
      let toolsUsed = false;
      for (const turn of interaction.slice(1)) {
        if (turn.role === "assistant") {
          assistantMessages += `${turn.content} \n`;
          if (turn.toolsCalled && turn.toolsCalled.length > 0) {
            toolsCalled.push(...turn.toolsCalled);
            toolsUsed = true;
          }
        }
      }
      result.push({
        user_messages: userMessages,
        assistant_messages: assistantMessages,
        tools_called: printToolsCalled(toolsCalled),
        available_tools: availableTools,
        tools_used: toolsUsed,
      });
    }
    return result;
  }

  private async getToolSelectionScore(
    u: UserInputAndTools,
  ): Promise<ToolSelectionScore> {
    const value = await systemOneScore(
      this,
      this.systemOneScoreSpec("tool_selection", u),
    );
    if (value !== undefined) {
      return {
        score: value,
        reason: formatDecisionReason(this, "tool selection", value),
      };
    }
    const prompt = this.getPrompt("get_tool_selection_score", {
      user_input: u.user_messages,
      assistant_messages: u.assistant_messages,
      tools_called: u.tools_called,
      available_tools: u.available_tools,
    });
    return generateWithSchema(this, prompt, ToolSelectionScoreSchema);
  }

  private async getArgumentCorrectnessScore(
    u: UserInputAndTools,
  ): Promise<ArgumentCorrectnessScore> {
    const value = await systemOneScore(
      this,
      this.systemOneScoreSpec("argument_correctness", u),
    );
    if (value !== undefined) {
      return {
        score: value,
        reason: formatDecisionReason(this, "argument correctness", value),
      };
    }
    const prompt = this.getPrompt("get_argument_correctness_score", {
      user_input: u.user_messages,
      assistant_messages: u.assistant_messages,
      tools_called: u.tools_called,
      available_tools: u.available_tools,
    });
    return generateWithSchema(this, prompt, ArgumentCorrectnessScoreSchema);
  }

  private systemOneScoreSpec(
    kind: "tool_selection" | "argument_correctness",
    u: UserInputAndTools,
  ): SystemOneScoreSpec | undefined {
    if (this.multimodal) return undefined;
    return {
      instructions: this.getPrompt(`_experimental_system_one_${kind}_score`),
      levels:
        kind === "tool_selection"
          ? TOOL_SELECTION_LEVELS
          : ARGUMENT_CORRECTNESS_LEVELS,
      state: {
        user_messages: u.user_messages,
        assistant_messages: u.assistant_messages,
        tools_called: u.tools_called,
        available_tools: u.available_tools,
      },
    };
  }

  systemOneEvalSpec(
    testCase: ConversationalTestCase,
  ): SystemOneEvalSpec | undefined {
    if (testCase.multimodal) return undefined;
    return {
      evaluationParams: [
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
        MultiTurnParams.TOOLS_CALLED,
      ],
      questions: parseQuestions(
        this.getPrompt("_experimental_system_one_questions"),
      ),
      extraState: { available_tools: [...this.availableTools] },
    };
  }

  private calculateScore(
    toolScores: ToolSelectionScore[],
    argScores: ArgumentCorrectnessScore[],
  ): number {
    const mean = (xs: { score: number }[]) =>
      xs.reduce((s, x) => s + x.score, 0) / Math.max(xs.length, 1);
    // Arguments are only scored on interactions that called a tool, so with
    // no tool calls there is nothing to take the minimum with.
    const score =
      argScores.length > 0
        ? Math.min(mean(toolScores), mean(argScores))
        : mean(toolScores);
    return this.applyStrictMode(score);
  }

  // Both reason types use the same template (mirrors Python; `get_tool_argument_final_reason` is unused).
  private async generateFinalReason(
    scores: { score: number; reason: string }[],
  ): Promise<string> {
    const allScoresAndReasons = scores
      .map((s) => `\nScore: ${s.score} \nReason: ${s.reason} \n`)
      .join("");
    const prompt = this.getPrompt("get_tool_selection_final_reason", {
      all_scores_and_reasons: allScoresAndReasons,
      final_score: this.score,
      threshold: this.threshold,
    });
    const { reason } = await generateWithSchema(this, prompt, ReasonSchema);
    return reason;
  }

  get name(): string {
    return "Tool Use";
  }
}
