import { z } from "zod";
import { AnthropicModel } from "@/models";
import {
  AnswerRelevancyMetric,
  FaithfulnessMetric,
  SummarizationMetric,
  TurnFaithfulnessMetric,
} from "@/metrics";
import { ConversationalTestCase, LLMTestCase, Turn } from "@/test-case";
import metricsBundle from "@/templates/metrics/templates.json";
import { toJsonSchema } from "@/models/utils";
import { AnswerRelevancyVerdictSchema } from "@/metrics/answer-relevancy/schema";
import { FaithfulnessVerdictSchema } from "@/metrics/faithfulness/schema";
import { SummarizationAlignmentVerdictSchema } from "@/metrics/summarization/schema";
import { FaithfulnessVerdictSchema as TurnFaithfulnessVerdictSchema } from "@/metrics/turn-faithfulness/schema";

/**
 * A judge that sends only the prompt (no response schema), as Anthropic does,
 * so the verdict word comes from the prompt text. One reply satisfies every
 * schema these metrics request; only the ambiguous verdict word varies.
 */
function judgeReplyingWith(
  ambiguousVerdict: string,
  prompts: string[] = [],
): AnthropicModel {
  const reply = JSON.stringify({
    truths: ["The store sells shoes."],
    claims: ["The store sells shoes.", "The store opens at 9am."],
    statements: ["The store sells shoes.", "The store opens at 9am."],
    verdicts: [
      { verdict: "yes", reason: null },
      { verdict: ambiguousVerdict, reason: "Not in the source." },
    ],
    questions: ["Does the store sell shoes?", "Does the store sell socks?"],
    answers: ["yes", "no"],
    reason: "ok",
  });
  const model = new AnthropicModel({
    model: "claude-sonnet-4-5",
    apiKey: "offline",
  });
  Reflect.set(model, "client", {
    messages: {
      create: async (request: { messages: { content: unknown }[] }) => {
        prompts.push(JSON.stringify(request.messages[0].content));
        return {
          content: [{ type: "text", text: reply }],
          usage: { input_tokens: 1, output_tokens: 1 },
        };
      },
    },
  });
  return model;
}

const ragCase = new LLMTestCase({
  input: "What does the store sell?",
  actualOutput: "The store sells shoes. It opens at 9am.",
  retrievalContext: ["The store sells shoes."],
});

const summaryCase = new LLMTestCase({
  input: "The store sells shoes. It does not sell socks.",
  actualOutput: "The store sells shoes. It opens at 9am.",
});

const conversation = new ConversationalTestCase({
  turns: [
    new Turn({ role: "user", content: "Does the store sell shoes?" }),
    new Turn({
      role: "assistant",
      content: "The store sells shoes. It opens at 9am.",
      retrievalContext: ["The store sells shoes."],
    }),
  ],
});

type Measure = (verdict: string) => Promise<number>;

const cases: [string, Measure, number][] = [
  [
    "FaithfulnessMetric",
    (v) =>
      new FaithfulnessMetric({
        model: judgeReplyingWith(v),
        showIndicator: false,
      }).measure(ragCase),
    1,
  ],
  [
    "FaithfulnessMetric (penalizeAmbiguousClaims)",
    (v) =>
      new FaithfulnessMetric({
        model: judgeReplyingWith(v),
        penalizeAmbiguousClaims: true,
        showIndicator: false,
      }).measure(ragCase),
    0.5,
  ],
  [
    "AnswerRelevancyMetric",
    (v) =>
      new AnswerRelevancyMetric({
        model: judgeReplyingWith(v),
        showIndicator: false,
      }).measure(ragCase),
    1,
  ],
  [
    "SummarizationMetric",
    (v) =>
      new SummarizationMetric({
        model: judgeReplyingWith(v),
        assessmentQuestions: [
          "Does the store sell shoes?",
          "Does the store sell socks?",
        ],
        showIndicator: false,
      }).measure(summaryCase),
    0.5,
  ],
  [
    "TurnFaithfulnessMetric",
    (v) =>
      new TurnFaithfulnessMetric({
        model: judgeReplyingWith(v),
        showIndicator: false,
      }).measure(conversation),
    1,
  ],
  [
    "TurnFaithfulnessMetric (penalizeAmbiguousClaims)",
    (v) =>
      new TurnFaithfulnessMetric({
        model: judgeReplyingWith(v),
        penalizeAmbiguousClaims: true,
        showIndicator: false,
      }).measure(conversation),
    0.5,
  ],
];

describe.each(cases)("%s", (_name, measure, expected) => {
  test("scores a 'borderline' verdict", async () => {
    await expect(measure("borderline")).resolves.toBe(expected);
  });

  test("still scores a legacy 'idk' verdict the same way", async () => {
    await expect(measure("idk")).resolves.toBe(expected);
  });
});

describe.each(["borderline", "idk"])(
  "an ambiguous ('%s') verdict reaches the reason prompt",
  (verdict) => {
    test("FaithfulnessMetric (penalizeAmbiguousClaims) lists it", async () => {
      const prompts: string[] = [];
      await new FaithfulnessMetric({
        model: judgeReplyingWith(verdict, prompts),
        penalizeAmbiguousClaims: true,
        showIndicator: false,
      }).measure(ragCase);
      expect(prompts.at(-1)).toContain("(Ambiguous) Not in the source.");
    });

    test("SummarizationMetric lists it as a redundancy", async () => {
      const prompts: string[] = [];
      await new SummarizationMetric({
        model: judgeReplyingWith(verdict, prompts),
        assessmentQuestions: ["Does the store sell shoes?"],
        showIndicator: false,
      }).measure(summaryCase);
      expect(prompts.at(-1)).toContain("Not in the source.");
    });
  },
);

test("the verdict JSON schema sent to providers is a plain enum", () => {
  expect(JSON.stringify(toJsonSchema(FaithfulnessVerdictSchema))).toContain(
    '"enum":["yes","no","borderline"]',
  );
});

/**
 * Every verdict word a bundled prompt asks the judge for: quoted words on a
 * line that also offers 'yes', plus definition bullets like `- "borderline" =`.
 */
function verdictWordsIn(template: string): string[] {
  const words = new Set<string>();
  for (const line of template.split("\n")) {
    const quoted = [...line.matchAll(/['"]([a-z]+)['"]/g)].map((m) => m[1]);
    if (quoted.includes("yes")) quoted.forEach((w) => words.add(w));
    const bullet = line.match(/^\s*-\s*['"]([a-z]+)['"]\s*[:=(]/);
    if (bullet) words.add(bullet[1]);
  }
  words.delete("verdict");
  words.delete("reason");
  return [...words].sort();
}

const bundle = metricsBundle as Record<string, Record<string, string>>;

const promptSchemas: [string, string, z.ZodTypeAny][] = [
  ["FaithfulnessMetric", "generate_verdicts", FaithfulnessVerdictSchema],
  ["AnswerRelevancyMetric", "generate_verdicts", AnswerRelevancyVerdictSchema],
  [
    "SummarizationMetric",
    "generate_alignment_verdicts",
    SummarizationAlignmentVerdictSchema,
  ],
  [
    "TurnFaithfulnessMetric",
    "generate_verdicts",
    TurnFaithfulnessVerdictSchema,
  ],
];

test.each(promptSchemas)(
  "%s.%s: every verdict word the prompt asks for parses",
  (metric, template, schema) => {
    const words = verdictWordsIn(bundle[metric][template]);
    expect(words).toEqual(expect.arrayContaining(["borderline", "no", "yes"]));
    for (const verdict of words) {
      expect(schema.safeParse({ verdict, reason: null }).success).toBe(true);
    }
  },
);
