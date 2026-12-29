import {
  BaseClassifier,
  NONE_LABEL,
  type ClassifiableTestCase,
  type Classification,
  type Label,
} from "@/classifiers/base-classifier";
import {
  describeConversation,
  describeSingleTurn,
  fitText,
  fitTrace,
  fitTurns,
  MAX_CONTENT_CHARS,
  traceOf,
  TRUNCATION_MARKER,
  turnsOf,
} from "@/classifiers/content";
import { classifyWithDecisionModel } from "@/classifiers/decision-model";
import {
  blamesTruncationMarker,
  citableFields,
  TRUNCATION_MARKER_REASON,
  verifyEvidence,
} from "@/classifiers/evidence";
import { generate, stopwatch } from "@/classifiers/generate";
import {
  mergeNewLabels,
  type LabelPool,
  type MergedLabels,
} from "@/classifiers/label-discovery";
import {
  cleanReason,
  formatLabels,
  normalizeLabels,
  resolveLabel,
  resolveSuggestedLabel,
  type ResolvedLabel,
} from "@/classifiers/labels";
import { reviewClassifications } from "@/classifiers/review";
import {
  classificationSchema,
  LABEL_REVIEW,
  type ClassificationResult,
  type ReviewSchema,
} from "@/classifiers/schema";
import { serialize, type JsonObject } from "@/classifiers/serialize";
import {
  configuredEvalMode,
  EvalMode,
  type EvalModeName,
} from "@/config/eval-mode";
import { startIndicator } from "@/metrics/indicator";
import { initializeModel, initializeSystemOneModel } from "@/metrics/utils";
import type { DeepEvalBaseLLM } from "@/models";
import {
  initializeEmbeddingModel,
  type DeepEvalBaseEmbeddingModel,
} from "@/models/embeddings";
import type { DeepEvalBaseSystemOneModel } from "@/models/system-one/base-system-one-model";
import { inComponentScope, recordMetric } from "@/telemetry";
import type classifiersBundle from "@/templates/classifiers/templates.json";
import {
  camelizeVars,
  decamelizeVars,
  findOverride,
  type SnakeToCamel,
  type TemplateFn,
  type TemplateVars,
} from "@/templates/override";
import { hasTemplate, pyRepr, resolveTemplate } from "@/templates/resolver";
import { ConversationalTestCase, LLMTestCase } from "@/test-case";

export type ClassifierEvalMode = "llm" | "decision_model";

type ClassifierPrompts = Exclude<
  keyof (typeof classifiersBundle)["Classifier"],
  `_${string}`
>;

/** Your own version of a classifier's prompts. The rest stay as they are. */
export type ClassificationTemplate = Partial<
  Record<SnakeToCamel<ClassifierPrompts>, TemplateFn>
>;

/** Lets the judge propose labels of its own. */
export interface LabelDiscoveryConfig {
  /** Labels proposed before, to use again. */
  candidateLabels?: (string | Label)[];
  /** Finds labels that mean the same. Defaults to OpenAI's. */
  embeddingModel?: DeepEvalBaseEmbeddingModel | string;
  /** How alike two labels have to be to count as one. Defaults to 0.92. */
  similarityThreshold?: number;
  /** How many similar labels to compare a new one with. Defaults to 15. */
  topK?: number;
  /** The most new labels to add for one test case. */
  maxNewLabels?: number;
  /** Proposes labels only when none of the classifier's own fit. */
  model?: DeepEvalBaseLLM | string;
  /** With a decision model, how sure it has to be of a proposed label. */
  minConfidence?: number;
}

/** Has the judge quote what shows that a label applies. */
export interface EvidenceConfig {
  /** Defaults to 3. */
  maxItems?: number;
  /** Defaults to 300. */
  maxQuoteChars?: number;
}

/** Has each label checked again, and dropped if it doesn't hold up. */
export interface ReviewConfig {
  /** From 0 to 1. Defaults to 0.6. */
  minConfidence?: number;
}

/** What the judge should know about the application. */
export interface AgentProfile {
  description?: string;
  traceDescription?: string;
}

/** What every classifier that ships with DeepEval can be given. */
export interface ClassifierConfig {
  model?: DeepEvalBaseLLM | string;
  /** For `evalMode: "decision_model"`. */
  decisionModel?: DeepEvalBaseSystemOneModel | string;
  /** Defaults to the configured one. */
  evalMode?: ClassifierEvalMode;
  /** Defaults to true. */
  includeReason?: boolean;
  /** Lets the judge say that no label fits. */
  allowNone?: boolean;
  classificationTemplate?: ClassificationTemplate;
  /** Longer content is shortened. Defaults to 100,000. */
  maxContentChars?: number;
  evidenceConfig?: EvidenceConfig | null;
  reviewConfig?: ReviewConfig | null;
  agentProfile?: AgentProfile;
  /** Defaults to true. */
  showIndicator?: boolean;
}

export interface ClassifierOptions extends ClassifierConfig {
  name: string;
  /** Can be left out with a `labelDiscoveryConfig`. */
  labels?: readonly (string | Label)[];
  /** What the classifier is for. */
  description?: string;
  /** Assign every label that applies, rather than the best one. */
  multiLabel?: boolean;
  labelDiscoveryConfig?: LabelDiscoveryConfig;
}

export interface ClassificationReview {
  label: string;
  kept: boolean;
  confidence?: number;
  reason: string;
}

export interface ClassificationStep {
  classifications: Classification[];
  seconds: number;
}

/** What happened in each step of the last classification. */
export interface ClassifierSteps {
  classification?: ClassificationStep;
  /** When another model proposed the labels. */
  suggestion?: ClassificationStep;
  labelDiscovery?: {
    /** What each proposed label became. */
    mergedLabels: Record<string, string>;
    seconds: number;
  };
  review?: { reviews: ClassificationReview[]; seconds: number };
}

/** @internal What the judge is asked, and what it's shown. */
export interface ClassificationPrompt {
  text: string;
  /** What `content` is. */
  subject: "conversation" | "trace" | "test case";
  content: string;
  /** `content` before it became text, for turns and traces. */
  shown?: JsonObject[] | JsonObject | string;
  evidenceFields: string[];
}

/** @internal */
export function resolveClassifierEvalMode(evalMode?: ClassifierEvalMode) {
  if (evalMode === undefined)
    // There's nothing for the LLM to extract first, so no `hybrid`.
    return configuredEvalMode() === EvalMode.SYSTEM_ONE
      ? EvalMode.SYSTEM_ONE
      : EvalMode.LLM;
  if (evalMode === "decision_model") return EvalMode.SYSTEM_ONE;
  if (evalMode === "llm") return EvalMode.LLM;
  throw new Error(
    `Unsupported evalMode ${JSON.stringify(evalMode)}. Valid values: llm, decision_model.`,
  );
}

const TEMPLATE_CLASS = "Classifier";

/**
 * Labels a test case, conversation or trace with a judge, which picks from your
 * labels, and can quote its evidence, have its labels reviewed and propose new
 * ones.
 */
export class Classifier extends BaseClassifier {
  readonly name: string;
  declare evalMode: EvalModeName;
  readonly maxContentChars: number;
  readonly classificationTemplate?: ClassificationTemplate;
  readonly evidenceConfig?: Required<EvidenceConfig>;
  reviewConfig?: Required<ReviewConfig>;
  labelDiscoveryConfig?: LabelDiscoveryConfig;
  readonly agentProfile?: AgentProfile;
  steps: ClassifierSteps = {};
  /** @internal */
  labelPool: LabelPool;
  /** @internal The key of its prompts in the template bundle. */
  readonly templateClass: string = TEMPLATE_CLASS;
  /** @internal Whether its labels are all problems. */
  readonly findsIssues: boolean = false;

  constructor(options: ClassifierOptions) {
    super();
    const { labelDiscoveryConfig: discovery } = options;
    if (!options.name?.trim())
      throw new Error("A classifier's 'name' cannot be empty.");
    this.maxContentChars = options.maxContentChars ?? MAX_CONTENT_CHARS;
    if (this.maxContentChars <= TRUNCATION_MARKER.length)
      throw new Error(
        `'maxContentChars' must be greater than ${TRUNCATION_MARKER.length}.`,
      );
    this.name = options.name;
    this.labels =
      options.labels?.length || !discovery
        ? normalizeLabels(options.labels ?? [])
        : [];

    this.evalMode = resolveClassifierEvalMode(options.evalMode);
    const decides = this.evalMode === EvalMode.SYSTEM_ONE;
    if (decides && options.evidenceConfig)
      throw new Error(
        "'evidenceConfig' needs an LLM judge, so it can't be used with the 'decision_model' eval mode.",
      );
    if (decides && discovery && !discovery.model)
      throw new Error(
        "With the 'decision_model' eval mode, 'labelDiscoveryConfig' needs a 'model' to propose new labels.",
      );
    if (decides)
      this.decisionModel = initializeSystemOneModel(
        options.decisionModel,
        this.evalMode,
      );
    else this.model = initializeModel(options.model).model;
    this.evaluationModel = (this.model ?? this.decisionModel)?.getModelName();

    this.labelDiscoveryConfig = discovery && {
      ...discovery,
      // A decision model picks from the labels, so none are compared.
      ...(!decides && {
        embeddingModel: initializeEmbeddingModel(discovery.embeddingModel),
      }),
    };
    this.labelPool = {
      labels: discovery?.candidateLabels?.length
        ? normalizeLabels(discovery.candidateLabels)
        : [],
      vectors: new Map(),
    };
    this.description = options.description;
    this.includeReason = options.includeReason ?? true;
    this.allowNone = options.allowNone ?? false;
    this.multiLabel = options.multiLabel ?? false;
    this.showIndicator = options.showIndicator ?? true;
    this.classificationTemplate = options.classificationTemplate;
    this.evidenceConfig = options.evidenceConfig
      ? {
          maxItems: options.evidenceConfig.maxItems ?? 3,
          maxQuoteChars: options.evidenceConfig.maxQuoteChars ?? 300,
        }
      : undefined;
    this.reviewConfig = options.reviewConfig
      ? { minConfidence: options.reviewConfig.minConfidence ?? 0.6 }
      : undefined;
    this.agentProfile = options.agentProfile;
  }

  /** @internal */
  get reviewSchema(): ReviewSchema {
    return LABEL_REVIEW;
  }

  /** The labels proposed so far, along with those it was given to reuse. */
  get candidateLabels(): Label[] {
    return [...this.labelPool.labels];
  }

  override get hasFixedLabels(): boolean {
    return !this.labelDiscoveryConfig;
  }

  /** Copies share the labels they discover. */
  override copy(): this {
    const copy = super.copy();
    copy.labelPool = this.labelPool;
    return copy;
  }

  override cacheConfiguration(): Record<string, unknown> | undefined {
    // Its labels depend on the test cases before.
    if (this.labelDiscoveryConfig) return undefined;
    return {
      labels: this.labels,
      description: this.description,
      evaluationModel: this.evaluationModel,
      includeReason: this.includeReason,
      allowNone: this.allowNone,
      multiLabel: this.multiLabel,
      evalMode: this.evalMode,
      templateClass: this.templateClass,
      maxContentChars: this.maxContentChars,
      evidenceConfig: this.evidenceConfig,
      reviewConfig: this.reviewConfig,
      agentProfile: this.agentProfile,
      classificationTemplate: this.classificationTemplate,
    };
  }

  async classify(testCase: ClassifiableTestCase): Promise<string | undefined> {
    this.start(testCase);
    recordMetric(this.name, {
      asyncMode: true,
      inComponent: inComponentScope(),
      model: this.model,
    });
    const stopIndicator = this.showIndicator
      ? await startIndicator(this.describe())
      : undefined;
    try {
      if (this.evalMode === EvalMode.SYSTEM_ONE)
        await classifyWithDecisionModel([this], testCase);
      else if (this.labelDiscoveryConfig?.model)
        await this.labelThenDiscover(testCase);
      else {
        const prompt = this.buildPrompt(testCase);
        await this.assignLabels(testCase, prompt);
        await this.review(prompt);
      }
      return this.label;
    } finally {
      stopIndicator?.();
    }
  }

  /** @internal */
  start(testCase: ClassifiableTestCase): void {
    if (
      !(testCase instanceof LLMTestCase) &&
      !(testCase instanceof ConversationalTestCase)
    )
      throw new TypeError(
        `${this.constructor.name} expects an LLMTestCase or a ConversationalTestCase.`,
      );
    this.reset();
  }

  override reset(): void {
    super.reset();
    this.steps = {};
  }

  private async assignLabels(
    testCase: ClassifiableTestCase,
    prompt: ClassificationPrompt,
  ): Promise<void> {
    const stopClassifying = stopwatch();
    const schema = classificationSchema({
      suggests: this.labelDiscoveryConfig !== undefined,
      cites: this.evidenceConfig !== undefined,
      multiLabel: this.multiLabel,
    });
    const answer = await generate(this, prompt.text, schema);
    const results = "labels" in answer ? answer.labels : [answer];
    const classifying = stopClassifying();

    const stopMerging = stopwatch();
    const merged = await mergeNewLabels(this, results, prompt.subject);
    const merging = stopMerging();

    this.applyResults(results, testCase, prompt, merged);
    this.steps.classification = this.snapshot(classifying);
    if (this.labelDiscoveryConfig)
      this.steps.labelDiscovery = {
        mergedLabels: Object.fromEntries(
          [...merged].map(([proposed, { name }]) => [proposed, name]),
        ),
        seconds: merging,
      };
  }

  private async review(prompt: ClassificationPrompt): Promise<void> {
    if (!this.reviewConfig) return;
    const stop = stopwatch();
    const reviews = await reviewClassifications(
      this,
      prompt,
      this.reviewConfig.minConfidence,
    );
    this.steps.review = { reviews, seconds: stop() };
  }

  /** @internal */
  snapshot(seconds: number): ClassificationStep {
    return {
      classifications: this.classifications.map((each) => ({
        ...each,
        evidence: each.evidence.map((item) => ({ ...item })),
      })),
      seconds,
    };
  }

  // ==========================================
  // With another model to propose labels
  // ==========================================

  private async labelThenDiscover(
    testCase: ClassifiableTestCase,
  ): Promise<void> {
    if (this.labels.length) {
      const labeler = this.part();
      labeler.labelDiscoveryConfig = undefined;
      labeler.allowNone = true;
      await labeler.classify(testCase);
      this.take(labeler);
      this.steps.classification = labeler.steps.classification;
    }
    if (!this.classifications.length && this.error === undefined) {
      const discoverer = this.part();
      const { model } = initializeModel(this.labelDiscoveryConfig?.model);
      discoverer.labels = [];
      discoverer.labelDiscoveryConfig = {
        ...this.labelDiscoveryConfig,
        model: undefined,
      };
      discoverer.model = model;
      discoverer.evaluationModel = model.getModelName();
      await discoverer.classify(testCase);
      const declared = this.labels.map(({ name }) => name.toLowerCase());
      discoverer.classifications = discoverer.classifications.filter(
        ({ label }) => !declared.includes((label as string).toLowerCase()),
      );
      this.take(discoverer);
      if (!this.classifications.length && this.error === undefined) {
        this.reason = this.includeReason
          ? "None of the labels fit, and no new one was found."
          : undefined;
        if (!this.allowNone) this.error = this.describeUnresolved(undefined);
      }
      this.steps.suggestion = discoverer.steps.classification;
      this.steps.labelDiscovery = discoverer.steps.labelDiscovery;
    }
    if (this.reviewConfig && this.classifications.length)
      await this.review(this.buildPrompt(testCase));
  }

  /** A copy that does one part of the work. */
  private part(): this {
    const part = this.copy();
    part.reviewConfig = undefined;
    part.showIndicator = false;
    return part;
  }

  private take(part: Classifier): void {
    this.accrueUsage({
      cost: part.evaluationCost ?? null,
      inputTokens: part.inputTokens,
      outputTokens: part.outputTokens,
    });
    this.classifications = part.classifications;
    const [top] = this.classifications;
    this.label = top?.label;
    this.reason = top ? top.reason : (part.reason ?? this.reason);
    this.error = part.error;
  }

  // ==========================================
  // What the judge answered
  // ==========================================

  private applyResults(
    results: ClassificationResult[],
    testCase: ClassifiableTestCase,
    prompt: ClassificationPrompt,
    merged: MergedLabels,
  ): void {
    let whyNone: string | undefined;
    const unresolved: string[] = [];
    for (const result of results) {
      const reason = cleanReason(result.reason);
      let resolved = this.resolveResult(result, reason, prompt.subject);
      if (!resolved) {
        unresolved.push(result.label);
        continue;
      }
      if (resolved.origin === "none") {
        whyNone ||= reason;
        continue;
      }
      if (resolved.origin === "new") {
        const { name } = resolved;
        resolved = merged.get(name);
        if (!resolved) {
          whyNone ||= `Proposed new label "${name}", but 'maxNewLabels' was already reached.`;
          continue;
        }
      }
      const { name: label, description } = resolved;
      const cited = result.evidence ?? [];
      if (blamesTruncationMarker(label, description, reason, cited)) {
        whyNone ||= TRUNCATION_MARKER_REASON;
        continue;
      }
      const evidence = this.evidenceConfig
        ? verifyEvidence(cited, testCase, prompt, this.evidenceConfig)
        : [];
      const existing = this.classifications.find(
        (classification) => classification.label === label,
      );
      if (existing) {
        const unique = new Map(
          [...existing.evidence, ...evidence].map((item) => [
            JSON.stringify([
              item.field,
              item.quote,
              item.turnIndex,
              item.spanIndex,
            ]),
            item,
          ]),
        );
        existing.evidence = [...unique.values()].slice(
          0,
          this.evidenceConfig?.maxItems,
        );
        continue;
      }
      this.classifications.push({
        name: this.name,
        label,
        reason: this.includeReason ? reason : undefined,
        newLabelDescription: description,
        evidence,
      });
    }

    const [top] = this.classifications;
    this.label = top?.label;
    if (this.includeReason) this.reason = top ? top.reason : whyNone;
    if (!top && (unresolved.length || !this.allowNone))
      this.error = this.describeUnresolved(unresolved[0]);
  }

  /** @internal `undefined` when it isn't a label. */
  resolveResult(
    result: ClassificationResult,
    reason: string,
    subject: string,
  ): ResolvedLabel | undefined {
    if (this.labelDiscoveryConfig)
      return resolveSuggestedLabel({
        raw: result.label,
        description: result.new_label_description ?? undefined,
        reason,
        labels: this.labels,
        candidates: this.labelPool.labels,
        allowNone: this.allowNone,
        classifierName: this.name,
        subject,
      });
    const name = resolveLabel(result.label, this.labels, this.allowNone);
    if (name === undefined) return undefined;
    return { origin: name === NONE_LABEL ? "none" : "declared", name };
  }

  private describeUnresolved(answer: string | undefined): string {
    if (!answer) return "Judge returned no usable label.";
    const allowed = [
      ...this.labels,
      ...(this.labelDiscoveryConfig ? this.labelPool.labels : []),
    ].map(({ name }) => name);
    if (this.allowNone) allowed.push("or no classification");
    return `Judge returned '${answer}', which is not one of the allowed labels (${allowed.join(", ")}).`;
  }

  /** @internal Its `labelDiscoveryConfig`, with the defaults filled in. */
  get discovery() {
    const config = this.labelDiscoveryConfig;
    return {
      embeddingModel: initializeEmbeddingModel(config?.embeddingModel),
      similarityThreshold: config?.similarityThreshold ?? 0.92,
      topK: config?.topK ?? 15,
    };
  }

  // ==========================================
  // Prompts
  // ==========================================

  private buildPrompt(testCase: ClassifiableTestCase): ClassificationPrompt {
    const evidenceFields = citableFields(testCase);
    const budget = this.maxContentChars;

    if (testCase instanceof ConversationalTestCase) {
      const about = fitText(
        describeConversation(testCase),
        Math.floor(budget / 2),
      );
      const turns = fitTurns(
        turnsOf(testCase).map((turn, i) => ({ index: i + 1, ...turn })),
        budget - about.length,
      );
      const subject = "conversation";
      return {
        text: this.getPrompt("classify_multi_turn", {
          test_case_content: about,
          turns,
          ...this.sharedVariables(subject, evidenceFields),
        }),
        subject,
        content: `${about}\n\nTurns:\n${pyRepr(turns)}`,
        shown: turns,
        evidenceFields,
      };
    }

    if (testCase._traceDict != null) {
      const shown = fitTrace(traceOf(testCase), budget);
      const content = typeof shown === "string" ? shown : serialize(shown);
      const subject = "trace";
      return {
        text: this.getPrompt("classify_traced_single_turn", {
          trace_content: content,
          ...this.sharedVariables(subject, evidenceFields),
        }),
        subject,
        content,
        shown,
        evidenceFields,
      };
    }

    const content = describeSingleTurn(testCase, budget);
    const subject = "test case";
    return {
      text: this.getPrompt("classify_single_turn", {
        test_case_content: content,
        ...this.sharedVariables(subject, evidenceFields),
      }),
      subject,
      content,
      evidenceFields,
    };
  }

  private sharedVariables(
    subject: string,
    evidenceFields: string[],
  ): Record<string, unknown> {
    const {
      agentProfile,
      allowNone: allow_none,
      evidenceConfig,
      labelDiscoveryConfig,
    } = this;
    const candidates = labelDiscoveryConfig ? this.labelPool.labels : [];
    return {
      labels: formatLabels(this.labels),
      allow_none,
      multi_label: this.multiLabel,
      context: this.getPrompt("agent_profile", {
        name: this.name,
        description: this.description ?? null,
        has_context: agentProfile !== undefined,
        app_description: agentProfile?.description ?? null,
        trace_description: agentProfile?.traceDescription ?? null,
      }),
      reason_rules: this.getPrompt("reason_rules"),
      guidance: this.getPrompt("guidance"),
      cite_evidence: evidenceConfig
        ? this.getPrompt("cite_evidence", {
            subject,
            fields: evidenceFields.map((field) => `"${field}"`).join(", "),
            allow_none,
            max_items: evidenceConfig.maxItems,
            max_quote_chars: evidenceConfig.maxQuoteChars,
          })
        : "",
      suggest_labels: labelDiscoveryConfig
        ? this.getPrompt("suggest_labels", {
            allow_none,
            candidate_labels: candidates.length > 0,
            label_naming_rule: this.getPrompt("label_naming_rule"),
          })
        : "",
      candidate_labels: formatLabels(candidates),
    };
  }

  /** @internal A classifier without its own version of a prompt uses this one's. */
  getPrompt(method: string, variables: Record<string, unknown> = {}): string {
    const owner = hasTemplate("classifiers", this.templateClass, method)
      ? this.templateClass
      : TEMPLATE_CLASS;
    const render = (values: Record<string, unknown>) =>
      resolveTemplate("classifiers", owner, method, values);
    const override = findOverride(this.classificationTemplate, method);
    if (!override) return render(variables);
    const names = ["multimodal", ...Object.keys(variables)];
    const context = camelizeVars({
      multimodal: false,
      ...variables,
    }) as TemplateVars;
    return override(context, (changed) =>
      render(decamelizeVars(changed ?? context, names)),
    );
  }
}
