import { it, expect } from "vitest";
import "bencheval/vitest";
import { Golden, LLMTestCase, metrics } from "bencheval";
import { observe } from "bencheval/tracing";

class FakeMetric extends metrics.BaseMetric {
  private readonly ok: boolean;
  constructor(ok: boolean) {
    super(0.5);
    this.ok = ok;
  }
  get name(): string {
    return "TraceFake";
  }
  isSuccessful(): boolean {
    return this.success ?? false;
  }
  measure(): number {
    this.score = this.ok ? 0.9 : 0.1;
    this.success = this.ok;
    return this.score;
  }
}

const llmApp = observe({
  metrics: [new FakeMetric(true)],
  fn: async (query: string) => `answer to ${query}`,
});

it("an explicit test case works via the CLI-injected env", async () => {
  const tc = new LLMTestCase({ input: "q", actualOutput: "a" });
  await expect(tc).toPass([new FakeMetric(true)]);
});

it("a callback evaluates the observed trace", async () => {
  const golden = new Golden({ input: "What is 2+2?", expectedOutput: "4" });
  await expect(() => llmApp(golden.input)).toPass();
});
