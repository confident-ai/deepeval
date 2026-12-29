import type { EvalModeName } from "@/config/eval-mode";
import { copyInstance } from "@/metrics/copy";
import type { DeepEvalBaseLLM } from "@/models";
import type { DeepEvalBaseSystemOneModel } from "@/models/system-one/base-system-one-model";
import type { ModelUsage } from "@/models/utils";
import type { ConversationalTestCase, LLMTestCase } from "@/test-case";
import { observeMethods } from "@/tracing/internal";

export type ClassifiableTestCase = LLMTestCase | ConversationalTestCase;

/** What the judge answers when no label fits. */
export const NONE_LABEL = "NONE";

/**
 * A label a classifier can assign. The description is its boundary, the same
 * way G-Eval's criteria are the boundary for a score.
 */
export interface Label {
  name: string;
  description?: string;
}

/** A passage of the test case that shows a label applies. */
export interface Evidence {
  /** The field it's from, such as `actual_output`. */
  field: string;
  quote: string;
  note: string;
  spanIndex?: number;
  turnIndex?: number;
  /** Whether it was really found there. */
  matched: boolean;
}

/** One label a classifier gave one test case. */
export interface Classification {
  /** The classifier's. */
  name: string;
  /** Not set when it gave none. */
  label?: string;
  expectedLabel?: string | string[];
  /** Not set when the test case expected no label from this classifier. */
  success?: boolean;
  reason?: string;
  /** Set for a label that isn't one of the classifier's own. */
  newLabelDescription?: string;
  evidence: Evidence[];
  /** From the review, or the decision model. */
  confidence?: number;
  evaluationModel?: string;
  error?: string;
  evaluationCost?: number;
  inputTokenCount?: number;
  outputTokenCount?: number;
}

/** A classifier that gives one of its labels, or none when it's allowed to. */
export abstract class BaseClassifier {
  abstract readonly name: string;
  labels: Label[] = [];
  description?: string;
  /** The first of `classifications`. */
  label?: string;
  classifications: Classification[] = [];
  reason?: string;
  /** Set once it's compared with what the test case expected. */
  success?: boolean;
  error?: string;
  multiLabel = false;
  allowNone = false;
  includeReason = true;
  showIndicator = true;
  model?: DeepEvalBaseLLM;
  decisionModel?: DeepEvalBaseSystemOneModel;
  evalMode?: EvalModeName;
  evaluationModel?: string;
  evaluationCost?: number;
  inputTokens?: number;
  outputTokens?: number;
  /** The least decisive answer, when a decision model gave the labels. */
  confidence?: number | null;

  constructor() {
    observeMethods(this, { methods: ["classify"] });
  }

  /** Label a test case. Returns `label`, and keeps the result here. */
  abstract classify(
    testCase: ClassifiableTestCase,
  ): Promise<string | undefined>;

  /**
   * One that shares no results with this. `evaluate()` gives each test case its
   * own. Override it for a classifier that keeps state of another kind.
   */
  copy(): this {
    return copyInstance(this);
  }

  /**
   * What a result depends on, for one to be reused. It isn't by default, as a
   * classifier of your own can have options that aren't known here.
   */
  cacheConfiguration(): Record<string, unknown> | undefined {
    return undefined;
  }

  /** Whether it only ever assigns `labels`. */
  get hasFixedLabels(): boolean {
    return true;
  }

  /**
   * One expected label has to be among those assigned, and a list has to be
   * exactly those assigned.
   */
  isSuccessful(expectedLabel?: string | string[]): boolean | undefined {
    if (expectedLabel === undefined) {
      this.success = undefined;
    } else if (this.error !== undefined) {
      this.success = false;
    } else {
      const labels = this.classifications.length
        ? this.classifications.map(({ label }) => label)
        : [this.label];
      const assigned = new Set(
        labels.filter((label) => label !== undefined).map(normalizeLabel),
      );
      if (
        typeof expectedLabel === "string" &&
        normalizeLabel(expectedLabel) === normalizeLabel(NONE_LABEL)
      ) {
        this.success = assigned.size === 0;
      } else if (Array.isArray(expectedLabel)) {
        const expected = new Set(expectedLabel.map(normalizeLabel));
        this.success =
          expected.size === assigned.size &&
          [...expected].every((label) => assigned.has(label));
      } else {
        this.success = assigned.has(normalizeLabel(expectedLabel));
      }
    }
    return this.success;
  }

  accrueCost(cost: number | null): void {
    this.evaluationCost =
      cost != null && this.evaluationCost !== undefined
        ? this.evaluationCost + cost
        : undefined;
  }

  accrueUsage({ cost, inputTokens, outputTokens }: ModelUsage): void {
    this.accrueCost(cost);
    if (inputTokens != null)
      this.inputTokens = (this.inputTokens ?? 0) + inputTokens;
    if (outputTokens != null)
      this.outputTokens = (this.outputTokens ?? 0) + outputTokens;
  }

  /** Forget the last test case. */
  reset(): void {
    this.label = undefined;
    this.reason = undefined;
    this.classifications = [];
    this.success = undefined;
    this.error = undefined;
    this.confidence = undefined;
    this.evaluationCost = 0;
    this.inputTokens = undefined;
    this.outputTokens = undefined;
  }

  describe(): string {
    return `✨ You're running DeepEval's latest \x1b[38;2;106;0;255m${this.name} Classifier\x1b[0m! \x1b[38;2;55;65;81m(using ${this.evaluationModel})...\x1b[0m`;
  }
}

/** Labels that differ only by this are the same one. */
export const normalizeLabel = (label: string) => label.trim().toLowerCase();
