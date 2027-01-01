// SummarizationMetric pairs the judge's answers with the assessment questions
// by position, so the answer lists must have one entry per question (mirrors
// tests/test_metrics/test_summarization_answer_count.py).

import { SummarizationMetric } from "@/metrics/summarization/summarization";
import { AnswersSchema, VerdictsSchema } from "@/metrics/summarization/schema";
import { TruthsSchema, ClaimsSchema } from "@/metrics/faithfulness/schema";
import { DeepEvalBaseLLM } from "@/models";
import type { GenerationResult } from "@/models";
import { LLMTestCase } from "@/test-case";

const ORIGINAL = "The sky is blue. Grass is green.";
const SUMMARY = "Only the sky is blue.";

class CoverageJudge extends DeepEvalBaseLLM {
  constructor(
    private readonly originalAnswers: string[],
    private readonly summaryAnswers: string[],
  ) {
    super("coverage-judge");
  }

  async generate<T = string>(
    prompt: string,
    schema?: unknown,
  ): Promise<GenerationResult<T>> {
    let output: unknown;
    if (schema === AnswersSchema) {
      output = {
        answers: prompt.includes(ORIGINAL)
          ? this.originalAnswers
          : this.summaryAnswers,
      };
    } else if (schema === TruthsSchema) {
      output = { truths: ["The sky is blue.", "Grass is green."] };
    } else if (schema === ClaimsSchema) {
      output = { claims: ["The sky is blue."] };
    } else if (schema === VerdictsSchema) {
      output = { verdicts: [{ verdict: "yes" }] };
    } else {
      output = { reason: "Coverage checked." };
    }
    return { output: output as T, cost: 0 };
  }

  getModelName(): string {
    return "coverage-judge";
  }
}

function makeMetric(
  originalAnswers: string[],
  summaryAnswers: string[],
): SummarizationMetric {
  return new SummarizationMetric({
    model: new CoverageJudge(originalAnswers, summaryAnswers),
    assessmentQuestions: ["Is the sky blue?", "Is grass green?"],
    evalMode: "llm",
    showIndicator: false,
  });
}

const testCase = () =>
  new LLMTestCase({ input: ORIGINAL, actualOutput: SUMMARY });

describe("SummarizationMetric coverage answer counts", () => {
  it.each([
    [0, 0],
    [1, 1],
    [3, 3],
    [1, 2],
    [2, 3],
  ])(
    "rejects %i original / %i summary answers for 2 questions",
    async (originalCount, summaryCount) => {
      const metric = makeMetric(
        Array(originalCount).fill("yes"),
        Array(summaryCount).fill("yes"),
      );
      await expect(metric.measure(testCase())).rejects.toThrow(
        /Number of answers generated must match the number of assessment questions \(2\)/,
      );
    },
  );

  it.each([
    [["yes", "yes"], 1],
    [["yes", "no"], 0.5],
  ])(
    "scores every question when the counts match (%j)",
    async (summaryAnswers, expected) => {
      const metric = makeMetric(["yes", "yes"], summaryAnswers);
      await expect(metric.measure(testCase())).resolves.toBe(expected);
      expect(metric.coverageVerdicts.map((v) => v.question)).toEqual(
        metric.assessmentQuestions,
      );
      expect(metric.reason).toBe("Coverage checked.");
      expect(metric.success).toBe(true);
    },
  );
});
