import {
  Classifier,
  type ClassifierOptions,
  type EvidenceConfig,
  type ReviewConfig,
} from "@/classifiers/classifier";
import { ISSUE_REVIEW } from "@/classifiers/schema";

interface Checked {
  /** `null` to not ask for any. */
  evidenceConfig?: EvidenceConfig | null;
  /** `null` to keep every label. */
  reviewConfig?: ReviewConfig | null;
}

/** They quote evidence and review their labels unless told not to. */
const checked = ({ evidenceConfig = {}, reviewConfig = {} }: Checked) => ({
  evidenceConfig,
  reviewConfig,
});

export type IssueClassifierOptions = Omit<
  ClassifierOptions,
  "allowNone" | "multiLabel" | keyof Checked
> &
  Checked;

/**
 * Finds every problem an agent caused, each with evidence, and reviewed for
 * whether it did real harm that the agent wasn't told to do.
 */
export class IssueClassifier extends Classifier {
  override readonly templateClass: string = "IssueClassifier";
  override readonly findsIssues = true;

  constructor(options: IssueClassifierOptions) {
    super({
      evalMode: "llm",
      ...options,
      ...checked(options),
      allowNone: true,
      multiLabel: true,
    });
  }

  override get reviewSchema() {
    return ISSUE_REVIEW;
  }
}

export type TopicClassifierOptions = Omit<
  ClassifierOptions,
  "multiLabel" | "evalMode" | "decisionModel" | keyof Checked
> &
  Checked;

/** Labels what an interaction is mainly about, and not what it only mentions. */
export class TopicClassifier extends Classifier {
  override readonly templateClass: string = "TopicClassifier";

  constructor(options: TopicClassifierOptions) {
    super({
      ...options,
      ...checked(options),
      allowNone: options.allowNone ?? true,
      evalMode: "llm",
    });
  }
}

/** Labels what the user wanted to get done, and not the steps taken for it. */
export class UseCaseClassifier extends TopicClassifier {
  override readonly templateClass: string = "UseCaseClassifier";
}
