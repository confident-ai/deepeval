import { describe, expect, it } from "@jest/globals";
import { ToolCorrectnessMetric } from "@/metrics";
import { LLMTestCase, ToolCall, ToolCallParams } from "@/test-case";
import type { ToolCorrectnessMetricOptions } from "@/metrics/tool-correctness";

const tool = (
  name: string,
  fields: Omit<ConstructorParameters<typeof ToolCall>[0], "name"> = {},
) => new ToolCall({ name, ...fields });

async function measure(
  called: ToolCall[],
  expected: ToolCall[],
  options: ToolCorrectnessMetricOptions = {},
): Promise<ToolCorrectnessMetric> {
  const metric = new ToolCorrectnessMetric({
    showIndicator: false,
    ...options,
  });
  await metric.measure(
    new LLMTestCase({
      input: "Book me a flight.",
      actualOutput: "Booked.",
      toolsCalled: called,
      expectedTools: expected,
    }),
  );
  return metric;
}

describe("ToolCorrectnessMetric matching", () => {
  it("matches an expected tool without input parameters to any call", async () => {
    const metric = await measure(
      [tool("search", { inputParameters: { to: "NYC" } })],
      [tool("search")],
      {
        evaluationParams: [ToolCallParams.INPUT_PARAMETERS],
        shouldConsiderOrdering: true,
      },
    );
    expect(metric.score).toBe(1);
  });

  it("matches an expected tool without output to any call", async () => {
    const metric = await measure(
      [tool("search", { output: ["UA1"] })],
      [tool("search")],
      { evaluationParams: [ToolCallParams.OUTPUT], shouldExactMatch: true },
    );
    expect(metric.score).toBe(1);
  });

  it("does not compare input parameters the expected tool leaves unset", async () => {
    const metric = await measure(
      [tool("search", { inputParameters: { to: "NYC" } })],
      [tool("search")],
      { evaluationParams: [ToolCallParams.INPUT_PARAMETERS] },
    );
    expect(metric.score).toBe(1);
  });

  it("maximizes unordered repeated-call matches regardless of permutations", async () => {
    const wildcard = tool("search");
    const constrained = tool("search", { inputParameters: { city: "NYC" } });
    const other = tool("search", { inputParameters: { city: "LAX" } });
    for (const expected of [
      [wildcard, constrained],
      [constrained, wildcard],
    ]) {
      for (const called of [
        [constrained, other],
        [other, constrained],
      ]) {
        const metric = await measure(called, expected, {
          evaluationParams: [ToolCallParams.INPUT_PARAMETERS],
        });
        expect(metric.score).toBe(1);
        expect(metric.reason).toContain("All expected tools");
      }
    }
  });

  it("maximizes partial credit across repeated calls", async () => {
    const first = tool("search", { inputParameters: { a: 1, b: 2 } });
    const second = tool("search", { inputParameters: { a: 1, b: 9 } });
    const other = tool("search", { inputParameters: { a: 3, b: 2 } });
    const metric = await measure([second, other], [first, second], {
      evaluationParams: [ToolCallParams.INPUT_PARAMETERS],
    });
    expect(metric.score).toBeCloseTo(0.75);
  });

  it("never assigns one call to two expected calls", async () => {
    const metric = await measure(
      [tool("search")],
      [tool("search"), tool("search")],
    );
    expect(metric.score).toBe(0.5);
    expect(metric.reason).toContain("missing tools");
  });

  it("matches exhaustive assignments for small rectangular tool lists", () => {
    const options = { evaluationParams: [ToolCallParams.INPUT_PARAMETERS] };
    const choices = [
      tool("search"),
      tool("search", { inputParameters: { a: 1, b: 2 } }),
      tool("search", { inputParameters: { a: 1, b: 9 } }),
      tool("search", { inputParameters: { a: 3, b: 2 } }),
      tool("book"),
    ];
    function lists(length: number): ToolCall[][] {
      if (length === 0) return [[]];
      return lists(length - 1).flatMap((xs) => choices.map((x) => [...xs, x]));
    }
    function reference(expected: ToolCall[], called: ToolCall[]): number {
      if (!expected.length || !called.length) return 0;
      return Math.max(
        reference(expected.slice(1), called),
        ...called.map(
          (call, index) =>
            ToolCorrectnessMetric.matchToolCall(expected[0], call, options) +
            reference(
              expected.slice(1),
              called.filter((_, j) => j !== index),
            ),
        ),
      );
    }
    for (let m = 1; m <= 3; m++) {
      for (let n = 0; n <= 3; n++) {
        for (const expected of lists(m)) {
          for (const called of lists(n)) {
            const actual = ToolCorrectnessMetric.scoreToolCalls(
              called,
              expected,
              options,
            ).score;
            expect(actual).toBeCloseTo(reference(expected, called) / m, 10);
          }
        }
      }
    }
  });

  it("counts repeated identical calls separately", async () => {
    const metric = await measure(
      [tool("search"), tool("search")],
      [tool("search"), tool("search")],
    );
    expect(metric.score).toBe(1);
  });

  it("does not match a call without input parameters to an expected tool that has them", async () => {
    const metric = await measure(
      [tool("search")],
      [tool("search", { inputParameters: { to: "NYC" } })],
      { evaluationParams: [ToolCallParams.INPUT_PARAMETERS] },
    );
    expect(metric.score).toBe(0);
    expect(metric.reason).toContain(
      'different input parameters for ["search"]',
    );
  });

  it("treats empty expected input parameters as none expected", async () => {
    const metric = await measure(
      [tool("search", { inputParameters: { to: "NYC" } })],
      [tool("search", { inputParameters: {} })],
      { evaluationParams: [ToolCallParams.INPUT_PARAMETERS] },
    );
    expect(metric.score).toBe(0);
  });
});

describe("ToolCorrectnessMetric reason", () => {
  it("lists only tools that were not called as missing", async () => {
    const metric = await measure(
      [
        tool("item_not_arrived_flow", {
          inputParameters: { tracking: "MP867" },
          output: { status: "lost" },
        }),
      ],
      [tool("item_not_arrived_flow"), tool("cancel_order")],
    );
    expect(metric.score).toBe(0.5);
    expect(metric.reason).toContain('missing tools ["cancel_order"]');
  });

  it("names tools called with different input parameters", async () => {
    const metric = await measure(
      [tool("search", { inputParameters: { to: "LAX" } }), tool("book")],
      [tool("search", { inputParameters: { to: "NYC" } }), tool("book")],
      { evaluationParams: [ToolCallParams.INPUT_PARAMETERS] },
    );
    expect(metric.score).toBe(0.5);
    expect(metric.reason).toContain(
      'different input parameters for ["search"]',
    );
    expect(metric.reason).not.toContain("missing tools");
  });

  it("names tools called with a different output", async () => {
    const metric = await measure(
      [tool("search", { output: ["UA2"] })],
      [tool("search", { output: ["UA1"] })],
      { evaluationParams: [ToolCallParams.OUTPUT] },
    );
    expect(metric.score).toBe(0);
    expect(metric.reason).toContain('different output for ["search"]');
  });

  it("does not call a missing tool out of order", async () => {
    const metric = await measure(
      [tool("search")],
      [tool("search"), tool("book")],
      { shouldConsiderOrdering: true },
    );
    expect(metric.reason).toContain('missing tools ["book"]');
    expect(metric.reason).not.toContain("out-of-order");
  });

  it("names tools with different input parameters under ordering", async () => {
    const metric = await measure(
      [tool("search", { inputParameters: { to: "NYC", on: 1 } })],
      [tool("search", { inputParameters: { to: "NYC", on: 2 } })],
      {
        evaluationParams: [ToolCallParams.INPUT_PARAMETERS],
        shouldConsiderOrdering: true,
      },
    );
    expect(metric.score).toBe(0.5);
    expect(metric.reason).toContain(
      'different input parameters for ["search"]',
    );
  });

  it("says when no tools were expected", async () => {
    const metric = await measure([tool("search")], []);
    expect(metric.score).toBe(0);
    expect(metric.reason).toContain(
      'no tools were expected, but ["search"] were called',
    );
  });

  it("leaves the reason unset when includeReason is false", async () => {
    const metric = await measure([tool("search")], [tool("search")], {
      includeReason: false,
    });
    expect(metric.reason).toBeUndefined();
  });
});
