import { constructNonTurnsTestCaseString } from "@/metrics/conversational-g-eval/utils";
import { constructTestCaseString } from "@/metrics/g-eval/utils";
import {
  ConversationalTestCase,
  LLMTestCase,
  MultiTurnParams,
  SingleTurnParams,
  ToolCall,
  Turn,
} from "@/test-case";

const metadata = { tier: "premium", seats: 3 };

test("G-Eval's judge can read every kind of field", () => {
  const text = constructTestCaseString(
    [
      SingleTurnParams.INPUT,
      SingleTurnParams.METADATA,
      SingleTurnParams.TAGS,
      SingleTurnParams.TOOLS_CALLED,
      SingleTurnParams.EXPECTED_OUTPUT,
    ],
    new LLMTestCase({
      input: "Hi",
      metadata,
      tags: ["a", "b"],
      toolsCalled: [
        new ToolCall({ name: "search", inputParameters: { query: "x" } }),
      ],
    }),
  );
  expect(text).toContain("Input:\nHi \n");
  expect(text).toContain("Metadata:\n{'tier': 'premium', 'seats': 3} \n");
  expect(text).toContain("Tags:\n['a', 'b'] \n");
  expect(text).toContain('[ToolCall(\n    name="search"');
  expect(text).toContain('"query": "x"');
  expect(text).toContain("Expected Output:\nNone \n");
  expect(text).not.toContain("[object Object]");
});

test("so can the conversational one's", () => {
  const text = constructNonTurnsTestCaseString(
    [MultiTurnParams.METADATA, MultiTurnParams.TAGS],
    new ConversationalTestCase({
      turns: [new Turn({ role: "user", content: "Hi" })],
      metadata,
      tags: ["a"],
    }),
  );
  expect(text).toContain("{'tier': 'premium', 'seats': 3}");
  expect(text).toContain("['a']");
});
