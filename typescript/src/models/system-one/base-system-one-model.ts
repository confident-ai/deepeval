import type { ModelUsage } from "@/models/utils";
import type {
  ChoiceAnswer,
  ChoiceQuestion,
  NoulAnswer,
  NoulQuestion,
  ScoreAnswer,
  ScoreQuestion,
  SystemOneAnswers,
  SystemOneQuestion,
} from "@/models/system-one/schema";

export interface SystemOneDecision extends ModelUsage {
  answers: SystemOneAnswers;
}

/**
 * A model that answers typed questions about a `state` with calibrated
 * probabilities instead of generating text. Metrics use it for decisions
 * only; extraction and reasons stay on the LLM. Separate from
 * `DeepEvalBaseLLM` on purpose: it cannot generate, and an LLM cannot decide.
 */
export abstract class DeepEvalBaseSystemOneModel {
  modelName: string;
  /**
   * The most tokens a state and its longest question can have. `null` for no
   * limit, and Jev's when it's left out.
   */
  maxStateTokens?: number | null;
  /** The most tokens a whole request can have, in the same way. */
  maxRequestTokens?: number | null;

  constructor(modelName: string) {
    this.modelName = modelName;
  }

  abstract decide(
    state: unknown,
    questions: Record<string, SystemOneQuestion>,
  ): Promise<SystemOneDecision>;

  abstract getModelName(): string;

  async noul(
    state: unknown,
    questions: Record<string, NoulQuestion>,
  ): Promise<{ answers: Record<string, NoulAnswer> } & ModelUsage> {
    const { answers, ...usage } = await this.decide(state, questions);
    return { answers: answers.nouls, ...usage };
  }

  async choice(
    state: unknown,
    questions: Record<string, ChoiceQuestion>,
  ): Promise<{ answers: Record<string, ChoiceAnswer> } & ModelUsage> {
    const { answers, ...usage } = await this.decide(state, questions);
    return { answers: answers.choices, ...usage };
  }

  async score(
    state: unknown,
    questions: Record<string, ScoreQuestion>,
  ): Promise<{ answers: Record<string, ScoreAnswer> } & ModelUsage> {
    const { answers, ...usage } = await this.decide(state, questions);
    return { answers: answers.scores, ...usage };
  }
}
