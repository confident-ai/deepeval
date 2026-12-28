import { Api } from "@/confident/api";
import { ConversationalGolden, Persona } from "@/dataset";
import { DeepEvalBaseLLM } from "@/models";
import {
  ConversationSimulator,
  defaultSimulationNode,
  end,
  proceed,
  SimulationNode,
} from "@/simulate";
import { BaseClassifier } from "@/classifiers";
import { resetSettings } from "@/config/settings";
import { evaluate } from "@/evaluate";
import { ConversationalTestCase, Turn } from "@/test-case";

/** Answers each kind of prompt the simulator sends. */
class FakeModel extends DeepEvalBaseLLM {
  prompts: string[] = [];
  edge: number | null = null;
  completeAfter = Infinity;
  private checks = 0;
  private inputs = 0;

  async generate(prompt: string): Promise<any> {
    this.prompts.push(prompt);
    const output = prompt.includes("Conversation Completion Checker")
      ? { is_complete: ++this.checks >= this.completeAfter, reason: "" }
      : prompt.includes("You are routing")
        ? { index: this.edge, reason: null }
        : // As text, which is what a model that ignores the schema returns.
          JSON.stringify({ simulated_input: `user ${++this.inputs}` });
    return { output, cost: 0.5 };
  }
  getModelName() {
    return "fake";
  }
}

const golden = (extra = {}) =>
  new ConversationalGolden({ scenario: "A refund.", ...extra });
const echo = async ({ input }: { input: string }) => `re: ${input}`;
const contents = (turns: Turn[]) => turns.map(({ content }) => content);

let model: FakeModel;
beforeEach(() => {
  model = new FakeModel("fake");
  delete process.env.CONFIDENT_API_KEY;
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "error").mockImplementation(() => {});
});
afterEach(() => jest.restoreAllMocks());

const simulate = async (options = {}, args = {}) => {
  const simulator = new ConversationSimulator({
    modelCallback: echo,
    simulatorModel: model,
    ...options,
  } as ConstructorParameters<typeof ConversationSimulator>[0]);
  const conversations = await simulator.simulate({
    conversationalGoldens: [golden()],
    maxUserSimulations: 2,
    showProgress: false,
    stream: false,
    ...args,
  });
  return { simulator, conversations, turns: conversations[0].turns };
};

test("the user and the agent take turns, up to the limit", async () => {
  const { turns, simulator } = await simulate();
  expect(contents(turns)).toEqual([
    "user 1",
    "re: user 1",
    "user 2",
    "re: user 2",
  ]);
  expect(turns.map(({ role }) => role)).toEqual([
    "user",
    "assistant",
    "user",
    "assistant",
  ]);
  expect(simulator.simulationCost).toBe(1);
});

test("existing turns are continued, and the golden isn't changed", async () => {
  const given = [new Turn({ role: "user", content: "hi" })];
  const conversationalGoldens = [golden({ turns: given })];
  const { turns } = await simulate(
    {},
    { conversationalGoldens, maxUserSimulations: 1 },
  );
  expect(contents(turns)).toEqual(["hi", "re: hi", "user 1", "re: user 1"]);
  expect(given).toHaveLength(1);
  const empty = await simulate(
    {},
    { conversationalGoldens: [golden({ turns: [] })] },
  );
  expect(empty.turns).toHaveLength(4);
});

test("it stops once the expected outcome is met", async () => {
  model.completeAfter = 1;
  const { turns } = await simulate(
    {},
    {
      conversationalGoldens: [golden({ expectedOutcome: "Refunded." })],
      maxUserSimulations: 9,
    },
  );
  expect(turns).toHaveLength(2);
});

test("a stoppingController replaces the expected outcome", async () => {
  const seen: number[] = [];
  const { turns } = await simulate(
    {
      stoppingController: ({
        simulatedUserTurns,
        lastAssistantTurn,
      }: {
        simulatedUserTurns: number;
        lastAssistantTurn?: Turn;
      }) => {
        seen.push(simulatedUserTurns);
        return lastAssistantTurn?.content === "re: user 2"
          ? end("done")
          : simulatedUserTurns === 0
            ? proceed()
            : undefined;
      },
    },
    { maxUserSimulations: 9 },
  );
  expect(turns).toHaveLength(4);
  expect(seen).toEqual([0, 1, 2]);
});

test("hooks see every turn, and a failing one is ignored", async () => {
  const lengths: number[] = [];
  const completed: number[] = [];
  await simulate(
    {},
    {
      onTurn: (turns: Turn[]) => {
        lengths.push(turns.length);
        throw new Error("no");
      },
      onSimulationComplete: (_testCase: unknown, index: number) =>
        completed.push(index),
    },
  );
  expect(lengths).toEqual([1, 2, 3, 4]);
  expect(completed).toEqual([0]);
});

test("maxConcurrent limits the conversations at once", async () => {
  let running = 0;
  let peak = 0;
  const { conversations } = await simulate(
    {
      maxConcurrent: 2,
      modelCallback: async () => {
        peak = Math.max(peak, ++running);
        await new Promise((resolve) => setTimeout(resolve, 5));
        running--;
        return new Turn({ role: "assistant", content: "ok" });
      },
    },
    {
      conversationalGoldens: ["a", "b", "c", "d"].map((name) =>
        golden({ name }),
      ),
    },
  );
  expect(peak).toBe(2);
  expect(conversations.map(({ name }) => name)).toEqual(["a", "b", "c", "d"]);
});

test("a persona and the language reach the prompt", async () => {
  await simulate(
    { language: "French" },
    {
      conversationalGoldens: [
        golden({
          persona: new Persona({
            name: "Ana",
            characteristics: "Impatient.",
            metadata: { order: 42 },
          }),
        }),
      ],
    },
  );
  expect(model.prompts[0]).toContain("Name: Ana");
  expect(model.prompts[0]).toContain('"order": 42');
  expect(model.prompts[0]).toContain("Language: French");
});

describe("simulationGraph", () => {
  const say = (text: string) => () => text;

  test("follows the edge that matches the reply, to a terminal node", async () => {
    const start = new SimulationNode(say("refund?"));
    const thanks = start.addNode(
      new SimulationNode(say("thanks"), { terminal: true }),
      "The refund was approved",
    );
    model.edge = 1;
    const { turns } = await simulate(
      { simulationGraph: start },
      { maxUserSimulations: 9 },
    );
    expect(thanks.terminal).toBe(true);
    expect(contents(turns)).toEqual([
      "refund?",
      "re: refund?",
      "thanks",
      "re: thanks",
    ]);
  });

  test("stays put when nothing matches, until maxVisits", async () => {
    const start = new SimulationNode(say("again"), { maxVisits: 2 });
    start.addNode(new SimulationNode(say("never")), "Something else");
    const { turns } = await simulate(
      { simulationGraph: start },
      { maxUserSimulations: 9 },
    );
    expect(contents(turns)).toEqual([
      "again",
      "re: again",
      "again",
      "re: again",
    ]);
  });

  test("the default node takes a template", async () => {
    await simulate({
      simulationGraph: defaultSimulationNode({
        template: { simulateFirstUserTurn: () => "MY PROMPT" },
      }),
    });
    expect(model.prompts[0]).toBe("MY PROMPT");
    expect(model.prompts[1]).toContain("generate the next user input");
  });

  test("a node can't speak for the agent", async () => {
    const node = new SimulationNode(
      () => new Turn({ role: "assistant", content: "x" }),
    );
    await expect(simulate({ simulationGraph: node })).rejects.toThrow("'user'");
  });
});

test("Confident AI plays the user when logged in, with no model set", async () => {
  process.env.CONFIDENT_API_KEY = "key";
  const send = jest
    .spyOn(Api.prototype, "sendRequest")
    .mockResolvedValue({ data: { userResponse: "hello", completed: false } });
  const { turns } = await simulate({ simulatorModel: undefined });
  expect(contents(turns)).toEqual(["hello", "re: hello", "hello", "re: hello"]);
  expect(send).toHaveBeenCalled();
  send.mockClear();
  await simulate();
  expect(send).not.toHaveBeenCalled();
});

test("Confident AI is only asked once the agent has replied", async () => {
  process.env.CONFIDENT_API_KEY = "key";
  const send = jest
    .spyOn(Api.prototype, "sendRequest")
    .mockResolvedValue({ data: { userResponse: "bye", completed: false } });
  await new ConversationSimulator({ modelCallback: echo }).simulate({
    stream: false,
    conversationalGoldens: [
      new ConversationalGolden({
        scenario: "s",
        expectedOutcome: "done",
        turns: [new Turn({ role: "user", content: "hi" })],
        persona: new Persona({
          characteristics: "Impatient",
          metadata: { account: "8841" },
        }),
      }),
    ],
    maxUserSimulations: 1,
    showProgress: false,
  });
  const sent = send.mock.calls.map(([, , body]) => body.conversationalGolden);
  expect(sent.length).toBeGreaterThan(0);
  for (const { turns, userDescription } of sent) {
    expect(turns.at(-1).role).toBe("assistant");
    // It has no field for the details, which would otherwise be lost.
    expect(userDescription).toContain("8841");
  }
});

test("wrong options are rejected", async () => {
  const create = (options: unknown) => () =>
    new ConversationSimulator(options as never);
  expect(create({})).toThrow("either");
  expect(create({ modelCallback: echo, voiceConfig: {} })).toThrow("either");
  expect(create({ voiceConfig: {} })).toThrow("VoiceConfig");
  expect(create({ modelCallback: echo, maxConcurrent: 0 })).toThrow(
    "at least 1",
  );
  await expect(simulate({}, { maxUserSimulations: 0 })).rejects.toThrow(
    "greater than 0",
  );
  await expect(
    simulate({ modelCallback: async () => ({ role: "user" }) }),
  ).rejects.toThrow("modelCallback");
});

describe("streaming to Confident AI", () => {
  type Body = Record<string, any>;
  let sent: { endpoint: string; body: Body }[];
  let send: jest.SpyInstance;
  const answer = (endpoint: string) =>
    endpoint === "/v1/test-run/stream"
      ? { data: { id: "run" }, link: "https://live" }
      : { data: { id: "run" }, link: "https://done" };
  const bodiesTo = (suffix: string) =>
    sent
      .filter(({ endpoint }) => endpoint.endsWith(suffix))
      .map(({ body }) => body);
  const events = () => bodiesTo("/events").flatMap(({ events }) => events);
  const evaluateAll = (cases: ConversationalTestCase[]) =>
    evaluate(cases, [], {
      classifiers: [new Polite()],
      displayConfig: { showIndicator: false, printResults: false },
      cacheConfig: { useCache: false, writeCache: false },
    });

  class Polite extends BaseClassifier {
    readonly name = "Polite";
    labels = [{ name: "yes" }];
    async classify() {
      return "yes";
    }
  }

  beforeEach(() => {
    process.env.CONFIDENT_API_KEY = "key";
    resetSettings();
    sent = [];
    send = jest
      .spyOn(Api.prototype, "sendRequest")
      .mockImplementation(async (_method, endpoint, body) => {
        sent.push({ endpoint, body });
        return answer(endpoint);
      });
  });
  afterEach(() => {
    delete process.env.CONFIDENT_API_KEY;
    resetSettings();
  });

  test("evaluating the conversations finishes the run they're in", async () => {
    const { conversations } = await simulate({}, { stream: true });
    const result = await evaluateAll(conversations);
    expect(result).toMatchObject({
      testRunId: "run",
      confidentLink: "https://done",
    });
    const [started, ...rest] = events();
    expect(started).toMatchObject({
      type: "CONVERSATIONAL_TEST_CASE_STARTED",
      simulating: true,
      conversationalTestCase: { scenario: "A refund." },
    });
    const last = rest[rest.length - 1];
    expect(last).toMatchObject({
      type: "CONVERSATIONAL_TEST_CASE_COMPLETED",
      testCaseUuid: started.testCaseUuid,
    });
    expect(last.conversationalTestCase).not.toHaveProperty("order");
    expect(rest[rest.length - 2].turns).toHaveLength(4);
    expect(bodiesTo("/complete")[0].testCaseUuids).toEqual([
      started.testCaseUuid,
    ]);
    // It isn't uploaded as another run as well.
    expect(bodiesTo("/v1/test-run")).toEqual([]);
  });

  test("the run is uploaded the usual way when streaming doesn't work", async () => {
    send.mockImplementation(async (_method, endpoint, body) => {
      sent.push({ endpoint, body });
      if (endpoint.includes("stream")) throw new Error("not found");
      return answer(endpoint);
    });
    const { conversations } = await simulate({}, { stream: true });
    await evaluateAll(conversations);
    expect(bodiesTo("/v1/test-run")).toHaveLength(1);
  });

  test("a simulation that fails ends its run", async () => {
    const modelCallback = async () => {
      throw new Error("agent down");
    };
    await expect(simulate({ modelCallback }, { stream: true })).rejects.toThrow(
      "agent down",
    );
    expect(bodiesTo("/fail")).toHaveLength(1);
  });
});
