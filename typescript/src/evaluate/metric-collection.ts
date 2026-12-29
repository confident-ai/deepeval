// Evaluates on Confident AI, with the metrics of a collection made there.

import { Api, Endpoints, HttpMethods } from "@/confident/api";
import { DeepEvalError } from "@/errors";
import { conversationFields, singleTurnFields } from "@/evaluate/confident";
import {
  resolveHyperparameters,
  type Hyperparameters,
} from "@/evaluate/hyperparameters";
import type { AnyTestCase, EvaluationResult } from "@/evaluate/types";
import { ConversationalTestCase, LLMTestCase } from "@/test-case";

export async function evaluateWithCollection(
  metricCollection: string,
  testCases: AnyTestCase[],
  options: { hyperparameters?: Hyperparameters; identifier?: string },
): Promise<EvaluationResult> {
  const conversations = testCases.filter(
    (testCase) => testCase instanceof ConversationalTestCase,
  );
  const singleTurns = testCases.filter(
    (testCase) => testCase instanceof LLMTestCase,
  );
  if (testCases.length === 0)
    throw new DeepEvalError("Provide at least one test case to evaluate.");
  if (conversations.length && singleTurns.length)
    throw new DeepEvalError(
      "A 'metricCollection' can't evaluate a mixture of LLMTestCases and ConversationalTestCases.",
    );

  const result = await new Api().sendRequest(
    HttpMethods.POST,
    Endpoints.EVALUATE_ENDPOINT,
    {
      metricCollection,
      ...(conversations.length
        ? {
            conversationalTestCases: conversations.map((testCase) => ({
              ...conversationFields(testCase),
              chatbotRole: testCase.chatbotRole,
              additionalMetadata: testCase.metadata,
            })),
          }
        : {
            llmTestCases: singleTurns.map((testCase) => ({
              ...singleTurnFields(testCase),
              flaky: testCase.flaky,
              additionalMetadata: testCase.metadata,
            })),
          }),
      hyperparameters: await resolveHyperparameters(options.hyperparameters),
      identifier: options.identifier,
    },
  );
  const link = result?.link ?? null;
  if (link)
    console.log(
      `✅ Evaluation successfully pushed to Confident AI! View at ${link}`,
    );
  return {
    testResults: [],
    confidentLink: link,
    testRunId: result?.data?.id ?? null,
  };
}
