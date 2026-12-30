import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import OpenAI from "openai";
import { afterAll, beforeAll, expect, it } from "vitest";
import "deepeval/vitest";
import { Golden } from "deepeval/dataset";
import { BaseMetric } from "deepeval/metrics";
import type { LLMTestCase } from "deepeval/test-case";

// An agent with no `observe`, integration or `init()`. It talks to a local
// server, so what's tested is only that its model calls are traced.
let server: Server;
let client: OpenAI;

beforeAll(async () => {
  server = createServer((_request, response) => {
    response.setHeader("content-type", "application/json");
    response.end(
      JSON.stringify({
        id: "1",
        object: "chat.completion",
        created: 0,
        model: "fake",
        choices: [
          {
            index: 0,
            finish_reason: "stop",
            message: { role: "assistant", content: "Paris" },
          },
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }),
    );
  });
  await new Promise<void>((resolve) => server.listen(0, resolve));
  const { port } = server.address() as AddressInfo;
  client = new OpenAI({
    apiKey: "unused",
    baseURL: `http://127.0.0.1:${port}/v1`,
  });
});

afterAll(() => {
  server.close();
});

async function ask(question: string): Promise<string> {
  const completion = await client.chat.completions.create({
    model: "fake",
    messages: [{ role: "user", content: question }],
  });
  return completion.choices[0].message.content ?? "";
}

class TracedCalls extends BaseMetric {
  constructor(private readonly expected: number) {
    super(1, { showIndicator: false });
    this.requiresTrace = true;
  }
  async measure(testCase: LLMTestCase): Promise<number> {
    const [root] = testCase._traceRootSpans ?? [];
    const spans = root?.children?.length ? root.children : [root];
    const calls = spans.filter((span) => span?.type === "llm").length;
    this.score =
      calls === this.expected && testCase.actualOutput === "It's Paris" ? 1 : 0;
    this.reason = `${calls} calls, output: ${testCase.actualOutput}`;
    this.isSuccessful();
    return this.score;
  }
  get name(): string {
    return "Traced Calls";
  }
}

const golden = new Golden({ input: "What is the capital of France?" });

it("traces an agent that isn't instrumented", async () => {
  await expect(golden).toPass([new TracedCalls(2)], {
    task: async ({ input }: Golden) => {
      await ask(`Plan: ${input}`);
      return `It's ${await ask(input)}`;
    },
  });
});
