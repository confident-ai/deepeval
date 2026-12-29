// How metrics talk to models: schema tolerance, cost honesty, and GEval's
// log-prob-weighted scoring.

import { z } from "zod";
import { AnswerRelevancyMetric } from "@/metrics/answer-relevancy/answer-relevancy";
import { GEval } from "@/metrics";
import { generateWithSchema } from "@/metrics/utils";
import { RelevancyVerdictSchema } from "@/metrics/topic-adherence/schema";
import { toJsonSchema } from "@/models/utils";
import {
  calculateWeightedSummedScore,
  evaluateGEvalPrompt,
} from "@/metrics/g-eval/utils";
import { DeepEvalBaseLLM } from "@/models";
import { LLMTestCase, SingleTurnParams } from "@/test-case";
import type {
  ContentTokenLogProbs,
  GenerationResult,
  RawGenerationOptions,
  RawGenerationResult,
} from "@/models";

const Schema = z.object({ statements: z.array(z.string()) });

/** Returns whatever it is told to, so each contract case can be posed exactly. */
class StubModel extends DeepEvalBaseLLM {
  constructor(
    private readonly result: { output: unknown; cost: number | null },
    private readonly raw?: (
      prompt: string,
      options?: RawGenerationOptions,
    ) => Promise<RawGenerationResult>,
  ) {
    super("stub-model");
    if (raw) {
      this.generateRaw = (prompt, options) => raw(prompt, options);
    }
  }

  async generate<T = string>(): Promise<GenerationResult<T>> {
    return this.result as GenerationResult<T>;
  }

  getModelName(): string {
    return "stub-model";
  }

  // No registry namespace, so nothing is known; GEval's gate needs a `true`.
  supportsLogProbs(): boolean {
    return this.raw !== undefined;
  }
}

function metricWith(model: DeepEvalBaseLLM): AnswerRelevancyMetric {
  const metric = new AnswerRelevancyMetric({ model });
  metric.evaluationCost = 0;
  return metric;
}

describe("generateWithSchema", () => {
  it("passes a model's already-parsed output straight through", async () => {
    const metric = metricWith(
      new StubModel({ output: { statements: ["a"] }, cost: 0 }),
    );
    await expect(generateWithSchema(metric, "p", Schema)).resolves.toEqual({
      statements: ["a"],
    });
  });

  it("recovers when a custom model ignores the schema and returns raw text", async () => {
    const metric = metricWith(
      new StubModel({
        output: 'Sure! {"statements": ["a", "b"]}',
        cost: 0,
      }),
    );
    await expect(generateWithSchema(metric, "p", Schema)).resolves.toEqual({
      statements: ["a", "b"],
    });
  });

  it("explains the schema contract when the output can't be salvaged", async () => {
    const metric = metricWith(
      new StubModel({ output: "no json here", cost: 0 }),
    );
    await expect(generateWithSchema(metric, "p", Schema)).rejects.toThrow(
      /must honor its `schema` argument/,
    );
  });

  it("folds the case of a topic adherence verdict (#3775)", async () => {
    for (const [raw, verdict] of [
      ["tp", "TP"],
      ["Tn", "TN"],
      [" fp ", "FP"],
      ["fn\n", "FN"],
    ]) {
      const metric = metricWith(
        new StubModel({
          output: JSON.stringify({ verdict: raw, reason: "x" }),
          cost: 0,
        }),
      );
      await expect(
        generateWithSchema(metric, "p", RelevancyVerdictSchema),
      ).resolves.toEqual({ verdict, reason: "x" });
    }
  });

  it("still rejects a topic adherence verdict outside the vocabulary", async () => {
    const metric = metricWith(
      new StubModel({
        output: JSON.stringify({ verdict: "maybe", reason: "x" }),
        cost: 0,
      }),
    );
    await expect(
      generateWithSchema(metric, "p", RelevancyVerdictSchema),
    ).rejects.toThrow(/must honor its `schema` argument/);
  });

  it("still sends providers the verdict enum for structured output", () => {
    const jsonSchema = toJsonSchema(RelevancyVerdictSchema) as {
      properties: { verdict: { enum?: string[] } };
    };
    expect(jsonSchema.properties.verdict.enum).toEqual([
      "TP",
      "TN",
      "FP",
      "FN",
    ]);
  });
});

describe("cost accrual", () => {
  it("adds up costs the model reports", async () => {
    const metric = metricWith(
      new StubModel({ output: { statements: [] }, cost: 0.25 }),
    );
    await generateWithSchema(metric, "p", Schema);
    await generateWithSchema(metric, "p", Schema);
    expect(metric.evaluationCost).toBe(0.5);
  });

  it("reports unknown rather than free once a cost is unpriced", async () => {
    const metric = metricWith(
      new StubModel({ output: { statements: [] }, cost: null }),
    );
    await generateWithSchema(metric, "p", Schema);
    expect(metric.evaluationCost).toBeUndefined();
  });

  it("stays unknown even if a later call does report a cost", () => {
    const metric = metricWith(
      new StubModel({ output: { statements: [] }, cost: null }),
    );
    metric.accrueCost(null);
    metric.accrueCost(0.5);
    expect(metric.evaluationCost).toBeUndefined();
  });
});

/** `logprob = ln(p)`, so callers can write probabilities directly. */
function tokenLogProbs(
  token: string,
  alternatives: Record<string, number>,
): ContentTokenLogProbs {
  return {
    token,
    logprob: Math.log(alternatives[token] ?? 1),
    topLogProbs: Object.entries(alternatives).map(([t, p]) => ({
      token: t,
      logprob: Math.log(p),
    })),
  };
}

describe("calculateWeightedSummedScore", () => {
  it("weights the score by the probability of each candidate", () => {
    const logProbs = [tokenLogProbs("8", { "8": 0.7, "7": 0.3 })];
    // (8*0.7 + 7*0.3) / 1.0
    expect(calculateWeightedSummedScore(8, logProbs)).toBeCloseTo(7.7, 10);
  });

  it("renormalizes after dropping candidates under 1% probability", () => {
    const logProbs = [tokenLogProbs("9", { "9": 0.8, "8": 0.2, "1": 0.001 })];
    expect(calculateWeightedSummedScore(9, logProbs)).toBeCloseTo(8.8, 10);
  });

  it("ignores non-decimal candidates", () => {
    const logProbs = [
      tokenLogProbs("5", { "5": 0.6, " ": 0.3, "4": 0.4, four: 0.2 }),
    ];
    // (5*0.6 + 4*0.4) / 1.0
    expect(calculateWeightedSummedScore(5, logProbs)).toBeCloseTo(4.6, 10);
  });

  it("keeps the raw score when nothing survives the filters", () => {
    const logProbs = [tokenLogProbs("3", { "3": 0.001, x: 0.002 })];
    expect(calculateWeightedSummedScore(3, logProbs)).toBe(3);
  });

  it("keeps the raw score when no token matches it", () => {
    const logProbs = [tokenLogProbs("2", { "2": 0.9 })];
    expect(calculateWeightedSummedScore(7, logProbs)).toBe(7);
  });

  it("keeps the raw score when the model reported no log probs", () => {
    expect(calculateWeightedSummedScore(6, undefined)).toBe(6);
  });

  it("drops a digit-split prefix that may start a larger score (#3517)", () => {
    // Raw 9; "1" is the first token of a possible 10, not the score 1.
    const logProbs = [
      tokenLogProbs("score", { score: 1 }),
      tokenLogProbs("9", { "9": 0.812, "1": 0.16, "8": 0.028 }),
      tokenLogProbs("}", { "}": 1 }),
    ];
    expect(calculateWeightedSummedScore(9, logProbs)).toBeCloseTo(
      (9 * 0.812 + 8 * 0.028) / (0.812 + 0.028),
      6,
    );
  });

  it("weights a multi-digit raw score split across tokens (#3517)", () => {
    const logProbs = [
      tokenLogProbs("score", { score: 1 }),
      tokenLogProbs("1", { "1": 0.7, "9": 0.3 }),
      tokenLogProbs("0", { "0": 0.95 }),
      tokenLogProbs("}", { "}": 1 }),
    ];
    expect(calculateWeightedSummedScore(10, logProbs)).toBeCloseTo(
      (10 * 0.7 * 0.95 + 9 * 0.3) / (0.7 * 0.95 + 0.3),
      6,
    );
  });

  it("keeps the raw score when no token span spells it", () => {
    const logProbs = [tokenLogProbs("7", { "7": 1 })];
    expect(calculateWeightedSummedScore(10, logProbs)).toBe(10);
  });

  it("weights a prefix fully when the range makes it unambiguous", () => {
    const logProbs = [tokenLogProbs("2", { "2": 0.6, "1": 0.4 })];
    expect(calculateWeightedSummedScore(2, logProbs, 9)).toBeCloseTo(
      2 * 0.6 + 1 * 0.4,
      6,
    );
  });

  it("ignores candidates outside the rubric range", () => {
    const logProbs = [tokenLogProbs("9", { "9": 0.5, "11": 0.5 })];
    expect(calculateWeightedSummedScore(9, logProbs)).toBe(9);
  });

  it("ignores candidates below the rubric minimum", () => {
    // Under a 1-5 rubric, "0" would pull the score below the range.
    const logProbs = [tokenLogProbs("1", { "1": 0.7, "0": 0.3 })];
    expect(calculateWeightedSummedScore(1, logProbs, 5, 1)).toBe(1);
    // A range that starts at 0 still weights "0" in.
    expect(calculateWeightedSummedScore(1, logProbs, 5)).toBeCloseTo(0.7, 6);
  });

  it.each(["Matched 5", "Good", "Great 🎉", "粗糙"])(
    "weights the score in either field order with reason %s",
    async (reason) => {
      for (const scoreFirst of [true, false]) {
        const fields = scoreFirst ? { score: 5, reason } : { reason, score: 5 };
        const output = JSON.stringify(fields);
        const data = Buffer.from(output);
        const tokens = Array.from(data, (byte) => {
          const text = Buffer.from([byte]).toString();
          return tokenLogProbs(text, { [text]: 1 });
        });
        tokens[data.indexOf('"score":') + '"score":'.length] = tokenLogProbs(
          "5",
          { "5": 0.6, "3": 0.4 },
        );
        for (const logProbs of [
          tokens,
          [...tokens, tokenLogProbs("<|im_end|>", {})],
        ]) {
          const metric = metricWith(
            new StubModel({ output: fields, cost: 0 }, async () => ({
              output,
              logProbs,
              cost: 0,
            })),
          );
          const [weighted] = await evaluateGEvalPrompt(metric, "p", {
            topLogprobs: 20,
            strictMode: false,
          });
          expect(weighted).toBeCloseTo(4.2);
        }
      }
    },
  );

  it("weights a complete candidate with a comma", () => {
    const tokens = [
      tokenLogProbs('{"score":', {}),
      tokenLogProbs("9,", { "9,": 0.6, "1,": 0.4, "1": 1, "1}": 1 }),
      tokenLogProbs('"reason":"ok"}', {}),
    ];
    expect(calculateWeightedSummedScore(9, tokens)).toBeCloseTo(5.8, 10);
  });

  it.each(["5.0", "5e0"])(
    "weights JSON %s before a repeated digit",
    (literal) => {
      const tokens = [
        tokenLogProbs('{"score":', {}),
        tokenLogProbs(literal + ",", { [literal + ","]: 0.6, "3,": 0.4 }),
        tokenLogProbs('"reason":"Matched ', {}),
        tokenLogProbs("5", { "5": 1 }),
        tokenLogProbs(' items"}', {}),
      ];
      const { score } = JSON.parse(tokens.map((t) => t.token).join(""));
      expect(calculateWeightedSummedScore(score, tokens)).toBeCloseTo(4.2, 10);
    },
  );

  it("weights a split decimal score", () => {
    const tokens = [
      tokenLogProbs('{"score":', {}),
      tokenLogProbs("5", { "5": 0.6, "3": 0.4 }),
      tokenLogProbs(".0}", { ".0}": 0.5 }),
    ];
    expect(calculateWeightedSummedScore(5, tokens)).toBeCloseTo(
      (5 * 0.3 + 3 * 0.4) / 0.7,
      10,
    );
  });

  it("weights a split score without using nested scores or changing JSON syntax", () => {
    const tokens = [
      tokenLogProbs('```json\n{"sco', {}),
      tokenLogProbs('re": 1', { 're": 1': 0.6, 're": 8': 0.4, "2": 1 }),
      tokenLogProbs("0,", { "0,": 0.75 }),
      tokenLogProbs('"reason":"} \\"score\\":10","extra":{"score":', {}),
      tokenLogProbs("10", { "7": 1 }),
      tokenLogProbs("}}\n```", {}),
    ];
    expect(calculateWeightedSummedScore(10, tokens)).toBeCloseTo(
      (10 * 0.6 * 0.75 + 8 * 0.4) / (0.6 * 0.75 + 0.4),
    );
  });

  it("uses the last span, so earlier digits in the reason do not win", () => {
    const logProbs = [
      tokenLogProbs("9", { "9": 1 }),
      tokenLogProbs("because", { because: 1 }),
      tokenLogProbs("6", { "6": 0.8, "5": 0.2 }),
    ];
    expect(calculateWeightedSummedScore(6, logProbs)).toBeCloseTo(5.8, 6);
  });
});

describe("evaluateGEvalPrompt", () => {
  const rawResult = async (): Promise<RawGenerationResult> => ({
    output: '{"score": 8, "reason": "solid"}',
    cost: 0.1,
    logProbs: [tokenLogProbs("8", { "8": 0.7, "7": 0.3 })],
  });

  it("weights the score when the model exposes log probs", async () => {
    const metric = metricWith(
      new StubModel(
        { output: { score: 8, reason: "solid" }, cost: 0 },
        rawResult,
      ),
    );
    const [score, reason] = await evaluateGEvalPrompt(metric, "p", {
      topLogprobs: 20,
      strictMode: false,
    });
    expect(score).toBeCloseTo(7.7, 10);
    expect(reason).toBe("solid");
  });

  it("keeps the weighted score inside scoreMin..scoreMax", async () => {
    const metric = metricWith(
      new StubModel(
        { output: { score: 1, reason: "weak" }, cost: 0 },
        async () => ({
          output: '{"score": 1, "reason": "weak"}',
          cost: 0,
          logProbs: [tokenLogProbs("1", { "1": 0.7, "0": 0.3 })],
        }),
      ),
    );
    const [score] = await evaluateGEvalPrompt(metric, "p", {
      topLogprobs: 20,
      strictMode: false,
      scoreMax: 5,
      scoreMin: 1,
    });
    expect(score).toBe(1);
  });

  it("keeps GEval's score at 0 or above for a rubric that starts above 0", async () => {
    // The judge gives the rubric minimum (1 of 1-5) with 30% on "0".
    const metric = new GEval({
      name: "Helpfulness",
      evaluationSteps: ["Judge how helpful the answer is."],
      evaluationParams: [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
      ],
      rubric: [
        { scoreRange: [1, 2], expectedOutcome: "Unhelpful." },
        { scoreRange: [3, 5], expectedOutcome: "Helpful." },
      ],
      model: new StubModel(
        { output: { score: 1, reason: "weak" }, cost: 0 },
        async () => ({
          output: '{"score": 1, "reason": "weak"}',
          cost: 0,
          logProbs: [tokenLogProbs("1", { "1": 0.7, "0": 0.3 })],
        }),
      ),
      showIndicator: false,
    });

    const score = await metric.measure(
      new LLMTestCase({ input: "q", actualOutput: "a" }),
    );
    expect(score).toBe(0);
  });

  it("returns the unweighted score in strict mode", async () => {
    const metric = metricWith(
      new StubModel(
        { output: { score: 8, reason: "solid" }, cost: 0 },
        rawResult,
      ),
    );
    const [score] = await evaluateGEvalPrompt(metric, "p", {
      topLogprobs: 20,
      strictMode: true,
    });
    expect(score).toBe(8);
  });

  it("falls back to the structured call when the raw path throws", async () => {
    const metric = metricWith(
      new StubModel(
        { output: { score: 4, reason: "fallback" }, cost: 0 },
        async () => {
          throw new Error("this provider rejects top_logprobs");
        },
      ),
    );
    const [score, reason] = await evaluateGEvalPrompt(metric, "p", {
      topLogprobs: 20,
      strictMode: false,
    });
    expect(score).toBe(4);
    expect(reason).toBe("fallback");
  });

  it("uses the structured call for a model with no generateRaw at all", async () => {
    const metric = metricWith(
      new StubModel({ output: { score: 6, reason: "plain" }, cost: 0 }),
    );
    const [score, reason] = await evaluateGEvalPrompt(metric, "p", {
      topLogprobs: 20,
      strictMode: false,
    });
    expect(score).toBe(6);
    expect(reason).toBe("plain");
  });

  it("passes the requested topLogprobs to the model", async () => {
    let seen: number | undefined;
    const metric = metricWith(
      new StubModel(
        { output: { score: 8, reason: "solid" }, cost: 0 },
        async (_prompt, options) => {
          seen = options?.topLogprobs;
          return rawResult();
        },
      ),
    );
    await evaluateGEvalPrompt(metric, "p", {
      topLogprobs: 5,
      strictMode: false,
    });
    expect(seen).toBe(5);
  });
});
