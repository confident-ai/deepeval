import { LLMTestCase, SingleTurnParams, ToolCall } from "@/test-case";
import { constructTestCaseString } from "@/metrics/g-eval/utils";

describe("GEval test case string", () => {
  it("renders tool calls instead of [object Object]", () => {
    const call = new ToolCall({
      name: "get_video",
      inputParameters: { topic: "alignment" },
      output: { start: 48 },
    });
    const testCase = new LLMTestCase({
      input: "Play the video",
      actualOutput: "Opened",
      toolsCalled: [call],
      expectedTools: [call],
    });
    for (const param of [
      SingleTurnParams.TOOLS_CALLED,
      SingleTurnParams.EXPECTED_TOOLS,
    ]) {
      const text = constructTestCaseString([param], testCase);
      expect(text).not.toContain("[object Object]");
      expect(text).toContain('name="get_video"');
      expect(text).toContain('"topic": "alignment"');
      expect(text).toContain('"start": 48');
    }
  });

  it("renders values that JSON cannot represent", () => {
    const circular: Record<string, unknown> = { id: 7n };
    circular.self = circular;
    const testCase = new LLMTestCase({
      input: "Count",
      actualOutput: "Done",
      toolsCalled: [
        new ToolCall({ name: "count", output: 42n }),
        new ToolCall({ name: "node", inputParameters: circular }),
      ],
    });
    const text = constructTestCaseString(
      [SingleTurnParams.TOOLS_CALLED],
      testCase,
    );
    expect(text).toContain("output=42n");
    expect(text).toContain("self: [Circular");
  });
});
