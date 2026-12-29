import { BaseMetric, resolveThreshold } from "@/metrics/base-metrics";
import { LLMTestCase, SingleTurnParams } from "@/test-case";
import { DeepEvalBaseLLM } from "@/models";
import type { DeepEvalBaseSystemOneModel } from "@/models/system-one";
import type { EvalModeName } from "@/config/eval-mode";
import {
  initializeMetricModels,
  generateWithSchema,
  constructVerboseLogs,
  prettifyList,
  resolveRetrievalContext,
} from "@/metrics/utils";
import {
  generateQagVerdicts,
  parseQuestions,
  runSystemOneEval,
  type SystemOneEvalSpec,
  type SystemOneVerdictSpec,
} from "@/metrics/system-one";
import {
  TruthsSchema,
  ClaimsSchema,
  VerdictsSchema,
  FaithfulnessScoreReasonSchema,
  type FaithfulnessVerdict,
} from "@/metrics/faithfulness/schema";
import { type MetricTemplateOverride } from "@/templates/override";
import { prepareMeasure } from "@/metrics/prepare-measure";

const TEMPLATE_CLASS = "FaithfulnessMetric";

export type FaithfulnessTemplateOverride =
  MetricTemplateOverride<"FaithfulnessMetric">;

function truthsLimitPhrase(limit?: number): string {
  if (limit == null) return " FACTUAL, undisputed truths";
  if (limit === 1)
    return " the single most important FACTUAL, undisputed truth";
  return ` the ${limit} most important FACTUAL, undisputed truths per document`;
}

function truthsMultimodalInstruction(multimodal: boolean): string {
  return multimodal ? " The excerpt may contain both text and images." : "";
}

function claimsMultimodalInstruction(multimodal: boolean): string {
  return multimodal
    ? " The excerpt may contain both text and images, so extract claims from " +
        "all provided content."
    : "";
}

export interface FaithfulnessMetricOptions {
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
  truthsExtractionLimit?: number;
  penalizeAmbiguousClaims?: boolean;
  evaluationTemplate?: FaithfulnessTemplateOverride;
}

/**
 * Faithfulness — does the `actualOutput` contradict the `retrievalContext`?
 * Extract truths from the context and claims from the output, judge each claim
 * against the truths, then score = non-contradicting / total.
 */
export class FaithfulnessMetric extends BaseMetric {
  truths: string[] = [];
  claims: string[] = [];
  verdicts: FaithfulnessVerdict[] = [];
  private readonly truthsExtractionLimit?: number;
  private readonly penalizeAmbiguousClaims: boolean;

  constructor(options: FaithfulnessMetricOptions = {}) {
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
      SingleTurnParams.ACTUAL_OUTPUT,
      SingleTurnParams.RETRIEVAL_CONTEXT,
    ];
    initializeMetricModels(this, options);
    this.truthsExtractionLimit =
      options.truthsExtractionLimit != null
        ? Math.max(options.truthsExtractionLimit, 0)
        : undefined;
    this.penalizeAmbiguousClaims = options.penalizeAmbiguousClaims ?? false;
  }

  cacheConfiguration(): Record<string, unknown> {
    return {
      truthsExtractionLimit: this.truthsExtractionLimit,
      penalizeAmbiguousClaims: this.penalizeAmbiguousClaims,
    };
  }

  async measure(testCase: LLMTestCase): Promise<number> {
    this.error = undefined;
    await this.startProgress();
    try {
      prepareMeasure(this, testCase);
      if (await runSystemOneEval(this, testCase)) return this.score as number;
      const retrievalContext = resolveRetrievalContext(
        testCase.retrievalContext ?? [],
      );

      this.truths = await this.generateTruths(retrievalContext);
      this.claims = await this.generateClaims(testCase.actualOutput!);
      this.verdicts = await this.generateVerdicts();
      this.score = this.calculateScore();
      this.reason = await this.generateReason();
      this.success = this.isSuccessful();

      this.verboseLogs = constructVerboseLogs(this, [
        `Truths (limit=${this.truthsExtractionLimit}):\n${prettifyList(this.truths)}`,
        `Claims:\n${prettifyList(this.claims)}`,
        `Verdicts:\n${prettifyList(this.verdicts)}`,
        `Score: ${this.score}\nReason: ${this.reason}`,
      ]);
      return this.score;
    } finally {
      this.stopProgress();
    }
  }

  private async generateTruths(retrievalContext: string[]): Promise<string[]> {
    const prompt = this.getPrompt("generate_truths", {
      retrieval_context: retrievalContext.join("\n\n"),
      limit: truthsLimitPhrase(this.truthsExtractionLimit),
      multimodal_instruction: truthsMultimodalInstruction(this.multimodal),
    });
    const { truths } = await generateWithSchema(this, prompt, TruthsSchema);
    return truths;
  }

  private async generateClaims(actualOutput: string): Promise<string[]> {
    const prompt = this.getPrompt("generate_claims", {
      actual_output: actualOutput,
      multimodal_instruction: claimsMultimodalInstruction(this.multimodal),
    });
    const { claims } = await generateWithSchema(this, prompt, ClaimsSchema);
    return claims;
  }

  systemOneEvalSpec(testCase: LLMTestCase): SystemOneEvalSpec | undefined {
    if (testCase.multimodal) return undefined;
    return {
      evaluationParams: [
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
      ],
      questions: parseQuestions(
        this.getPrompt("_experimental_system_one_questions"),
      ),
    };
  }

  private systemOneVerdictSpec(): SystemOneVerdictSpec<
    string,
    FaithfulnessVerdict
  > {
    return {
      instructions: this.getPrompt("_experimental_system_one_verdict"),
      items: this.claims,
      itemKey: "claim",
      state: { retrieval_context: this.truths },
      borderline: "idk",
    };
  }

  private async generateVerdicts(): Promise<FaithfulnessVerdict[]> {
    if (this.claims.length === 0) return [];
    return generateQagVerdicts(this, {
      systemOne: this.systemOneVerdictSpec(),
      llm: async () => {
        const prompt = this.getPrompt("generate_verdicts", {
          claims: this.claims,
          retrieval_context: this.truths.join("\n\n"),
        });
        const { verdicts } = await generateWithSchema(
          this,
          prompt,
          VerdictsSchema,
        );
        return verdicts;
      },
    });
  }

  private async generateReason(): Promise<string | undefined> {
    if (!this.includeReason) return undefined;
    const contradictions: (string | null | undefined)[] = [];
    for (const v of this.verdicts) {
      const vd = v.verdict.trim().toLowerCase();
      if (vd === "no") contradictions.push(v.reason);
      else if (vd === "idk" && this.penalizeAmbiguousClaims)
        contradictions.push(`(Ambiguous) ${v.reason}`);
    }
    const prompt = this.getPrompt("generate_reason", {
      contradictions,
      score: (this.score ?? 0).toFixed(2),
    });
    const { reason } = await generateWithSchema(
      this,
      prompt,
      FaithfulnessScoreReasonSchema,
    );
    return reason;
  }

  private calculateScore(): number {
    const total = this.verdicts.length;
    if (total === 0) return 1;
    let count = 0;
    for (const v of this.verdicts) {
      const vd = v.verdict.trim().toLowerCase();
      if (vd !== "no") count++;
      if (this.penalizeAmbiguousClaims && vd === "idk") count--;
    }
    const score = count / total;
    return this.applyStrictMode(score);
  }

  get name(): string {
    return "Faithfulness";
  }
}
