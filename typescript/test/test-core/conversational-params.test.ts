import { describe, expect, it } from "@jest/globals";
import { MissingTestCaseParamsError } from "@/errors";
import { BaseConversationalMetric } from "@/metrics/base-conversational-metric";
import { checkConversationalTestCaseParams } from "@/metrics/conversational-utils";
import { ConversationalTestCase, MultiTurnParams, Turn } from "@/test-case";

class StubConversationalMetric extends BaseConversationalMetric {
  constructor() {
    super(0.5);
  }

  measure(): number {
    return 0;
  }

  get name(): string {
    return "Turn Faithfulness";
  }
}

describe("conversational required params", () => {
  it("rejects a conversation with no retrievalContext when the metric needs it", () => {
    const testCase = new ConversationalTestCase({
      turns: [
        new Turn({ role: "user", content: "hello" }),
        new Turn({ role: "assistant", content: "hi" }),
      ],
    });
    const metric = new StubConversationalMetric();

    expect(() =>
      checkConversationalTestCaseParams(
        testCase,
        [MultiTurnParams.RETRIEVAL_CONTEXT],
        metric,
      ),
    ).toThrow(MissingTestCaseParamsError);
    expect(metric.error).toContain("retrieval_context");
  });

  it("rejects retrievalContext placed only on a user turn", () => {
    const testCase = new ConversationalTestCase({
      turns: [
        new Turn({
          role: "user",
          content: "hello",
          retrievalContext: ["refunds take 30 days"],
        }),
        new Turn({ role: "assistant", content: "hi" }),
      ],
    });
    const metric = new StubConversationalMetric();

    expect(() =>
      checkConversationalTestCaseParams(
        testCase,
        [MultiTurnParams.RETRIEVAL_CONTEXT],
        metric,
      ),
    ).toThrow(MissingTestCaseParamsError);
    expect(metric.error).toContain("retrieval_context");
  });

  it("accepts retrievalContext on any turn", () => {
    const testCase = new ConversationalTestCase({
      turns: [
        new Turn({ role: "user", content: "hello" }),
        new Turn({
          role: "assistant",
          content: "hi",
          retrievalContext: ["refunds take 30 days"],
        }),
      ],
    });
    const metric = new StubConversationalMetric();

    expect(() =>
      checkConversationalTestCaseParams(
        testCase,
        [MultiTurnParams.RETRIEVAL_CONTEXT],
        metric,
      ),
    ).not.toThrow();
  });
});
