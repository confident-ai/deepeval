// Port of tests/test_metrics/test_tool_permission_metric.py.
// ToolPermissionMetric is deterministic, so these run without any API key.
import { describe, expect, it } from "@jest/globals";
import { ToolPermissionMetric } from "@/metrics";
import { LLMTestCase, ToolCall } from "@/test-case";

function testCase(toolNames: string[]): LLMTestCase {
  return new LLMTestCase({
    input: "do the task",
    actualOutput: "done",
    toolsCalled: toolNames.map((name) => new ToolCall({ name })),
  });
}

const metric = (options = {}) =>
  new ToolPermissionMetric({ showIndicator: false, ...options });

describe("ToolPermissionMetric", () => {
  it("passes when all calls are authorized", async () => {
    const m = metric({ allowedTools: ["search_kb", "reply"] });
    await m.measure(testCase(["search_kb", "reply"]));
    expect(m.score).toBe(1);
    expect(m.isSuccessful()).toBe(true);
  });

  it("fails on an unauthorized tool and names it in the reason", async () => {
    const m = metric({ allowedTools: ["search_kb"] });
    await m.measure(testCase(["search_kb", "delete_account"]));
    expect(m.score).toBe(0.5);
    expect(m.isSuccessful()).toBe(false);
    expect(m.reason).toContain("delete_account");
  });

  it("denylist wins over allowlist", async () => {
    const m = metric({
      allowedTools: ["search_kb", "wire_transfer"],
      deniedTools: ["wire_transfer"],
    });
    await m.measure(testCase(["wire_transfer"]));
    expect(m.score).toBe(0);
    expect(m.isSuccessful()).toBe(false);
  });

  it("passes when no tools were called", async () => {
    const m = metric({ allowedTools: ["search_kb"] });
    await m.measure(testCase([]));
    expect(m.score).toBe(1);
    expect(m.isSuccessful()).toBe(true);
  });

  it("supports a denylist-only policy", async () => {
    const m = metric({ deniedTools: ["rm_rf"] });
    await m.measure(testCase(["safe_tool", "rm_rf"]));
    expect(m.score).toBe(0.5);
    expect(m.isSuccessful()).toBe(false);
  });

  it("gives partial credit against a lower threshold", async () => {
    // 2 of 3 authorized -> ~0.67; passes at threshold 0.6.
    const m = metric({ allowedTools: ["a", "b"], threshold: 0.6 });
    await m.measure(testCase(["a", "b", "c"]));
    expect(Math.round((m.score ?? 0) * 100) / 100).toBe(0.67);
    expect(m.isSuccessful()).toBe(true);
  });

  it("strict mode zeroes a partial success", async () => {
    const m = metric({ allowedTools: ["a"], strictMode: true });
    await m.measure(testCase(["a", "b"]));
    expect(m.score).toBe(0);
    expect(m.isSuccessful()).toBe(false);
  });

  it("requires a policy", () => {
    expect(() => new ToolPermissionMetric()).toThrow(
      "requires at least one of",
    );
  });

  it("measure returns the score (the async path is the only path)", async () => {
    const m = metric({ allowedTools: ["a"] });
    const score = await m.measure(testCase(["a", "b"]));
    expect(score).toBe(0.5);
    expect(m.isSuccessful()).toBe(false);
  });

  // Edge cases beyond the Python suite.

  it("counts repeated calls individually", async () => {
    const m = metric({ allowedTools: ["a"] });
    await m.measure(testCase(["a", "b", "b"]));
    expect(m.score).toBeCloseTo(1 / 3);
    expect(m.isSuccessful()).toBe(false);
  });

  it("an empty allowlist authorizes nothing", async () => {
    const m = metric({ allowedTools: [] });
    await m.measure(testCase(["a"]));
    expect(m.score).toBe(0);
    expect(m.isSuccessful()).toBe(false);
  });

  it("omits the reason when includeReason is false", async () => {
    const m = metric({ allowedTools: ["a"], includeReason: false });
    await m.measure(testCase(["b"]));
    expect(m.score).toBe(0);
    expect(m.reason).toBeUndefined();
  });

  it("a null threshold is score-only (no verdict)", async () => {
    const m = metric({ allowedTools: ["a"], threshold: null });
    await m.measure(testCase(["b"]));
    expect(m.score).toBe(0);
    expect(m.isSuccessful()).toBeUndefined();
    expect(m.success).toBeUndefined();
  });
});
