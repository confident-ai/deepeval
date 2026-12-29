import { MissingTestCaseParamsError } from "@/errors";
import { ArenaGEval } from "@/metrics/arena-g-eval";
import {
  ArenaTestCase,
  Contestant,
  LLMTestCase,
  SingleTurnParams,
} from "@/test-case";
import { ScriptedLLM } from "./system-one-fakes";

function arena(expectedOutput?: string) {
  return new ArenaTestCase({
    contestants: ["Paris", "Lyon"].map(
      (answer) =>
        new Contestant({
          name: answer,
          testCase: new LLMTestCase({
            input: "Capital of France?",
            actualOutput: answer,
            expectedOutput,
          }),
        }),
    ),
  });
}

function judge() {
  const model = new ScriptedLLM(null);
  const generate = jest
    .spyOn(model, "generate")
    .mockResolvedValueOnce({
      output: { winner: "Paris", reason: "correct" },
      cost: 0.1,
    })
    .mockResolvedValueOnce({
      output: { rewritten_reason: "Paris is correct" },
      cost: 0.2,
    });
  const metric = new ArenaGEval({
    name: "Accuracy",
    model,
    evaluationParams: [
      SingleTurnParams.ACTUAL_OUTPUT,
      SingleTurnParams.EXPECTED_OUTPUT,
    ],
    evaluationSteps: ["Choose the answer matching the reference."],
    showIndicator: false,
  });
  metric.usingNativeModel = true;
  return { metric, generate };
}

test("a skipped arena case does not inherit the previous verdict or cost", async () => {
  const { metric, generate } = judge();
  await expect(metric.measure(arena("Paris"))).resolves.toBe("Paris");
  expect(metric.evaluationCost).toBeCloseTo(0.3);
  expect(metric.verboseLogs).toContain("Winner: Paris");

  await expect(metric.measure(arena())).rejects.toThrow(
    MissingTestCaseParamsError,
  );
  expect(generate).toHaveBeenCalledTimes(2);
  expect(metric.evaluationCost).toBe(0);
  expect(metric.winner).toBeUndefined();
  expect(metric.reason).toBeUndefined();
  expect(metric.verboseLogs).toBeUndefined();
  expect(metric.success).not.toBe(true);
});

test("a failed rewrite keeps only the cost of the current case", async () => {
  const { metric, generate } = judge();
  await metric.measure(arena("Paris"));
  generate
    .mockResolvedValueOnce({
      output: { winner: "Lyon", reason: "different" },
      cost: 0.4,
    })
    .mockRejectedValueOnce(new Error("rewrite failed"));

  await expect(metric.measure(arena("Lyon"))).rejects.toThrow("rewrite failed");
  expect(metric.evaluationCost).toBe(0.4);
  expect(metric.isSuccessful()).toBe(false);
  expect(metric.winner).toBeUndefined();
  expect(metric.reason).toBeUndefined();
  expect(metric.verboseLogs).toBeUndefined();
});
