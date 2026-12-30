import { Api } from "@/confident/api";
import { ConversationalGolden, Persona } from "@/dataset";
import { DeepEvalBaseLLM } from "@/models";
import {
  ConversationSimulator,
  defaultSimulationNode,
  end,
  proceed,
  SimulationNode,
  type SimulationStep,
} from "@/simulate";
import { BaseClassifier } from "@/classifiers";
import { resetSettings } from "@/config/settings";
import { evaluate } from "@/evaluate";
import { ConversationalTestCase, MLLMImage, ToolCall, Turn } from "@/test-case";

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

test("Confident AI plays the user up to when the outcome is met", async () => {
  process.env.CONFIDENT_API_KEY = "key";
  let written = 0;
  const outcomes: unknown[] = [];
  jest
    .spyOn(Api.prototype, "sendRequest")
    .mockImplementation(async (_method, _endpoint, body) => {
      const { turns, expectedOutcome } = body.conversationalGolden;
      outcomes.push(expectedOutcome);
      const isMet = expectedOutcome && turns.length >= 4;
      // What it answers once it's met: the user's last message, as not completed.
      const userResponse = isMet ? turns.at(-2).content : `user ${++written}`;
      return { data: { userResponse, completed: false } };
    });
  const [{ turns }] = await new ConversationSimulator({
    modelCallback: echo,
  }).simulate({
    stream: false,
    showProgress: false,
    conversationalGoldens: [golden({ expectedOutcome: "done" })],
  });
  expect(turns).toHaveLength(4);
  expect(new Set(contents(turns)).size).toBe(4);
  // Writing a message with it would run into the same answer.
  expect(outcomes).toEqual([undefined, "done", undefined, "done"]);
});

test("Confident AI isn't sent images it can't see", async () => {
  process.env.CONFIDENT_API_KEY = "key";
  const send = jest.spyOn(Api.prototype, "sendRequest");
  const image = new MLLMImage({ dataBase64: "aGk=", mimeType: "image/png" });
  await expect(
    simulate(
      { simulatorModel: undefined },
      { conversationalGoldens: [golden({ scenario: `Look at ${image}` })] },
    ),
  ).rejects.toThrow("'simulatorModel' that can read images");
  expect(send).not.toHaveBeenCalled();
});

test("a conversation that fails stops the others", async () => {
  let calls = 0;
  const modelCallback = async () => {
    if (++calls === 3) throw new Error("agent down");
    return "ok";
  };
  await expect(
    simulate(
      { modelCallback },
      {
        conversationalGoldens: [golden(), golden(), golden()],
        maxUserSimulations: 10,
      },
    ),
  ).rejects.toThrow("agent down");
  expect(calls).toBeLessThanOrEqual(5);
});

test("a conversation has to have something in it", async () => {
  await expect(simulate({ stoppingController: () => end() })).rejects.toThrow(
    "golden 1 ended before anything was said",
  );
});

test("wrong options are rejected", async () => {
  const create = (options: unknown) => () =>
    new ConversationSimulator(options as never);
  await expect(simulate({ modelCallback: undefined })).rejects.toThrow(
    "either",
  );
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

describe("nextTurn", () => {
  const say = (text: string) => () => text;
  const hi = new Turn({ role: "user", content: "hi" });
  const hello = new Turn({ role: "assistant", content: "hello" });
  const routed = () => {
    const root = new SimulationNode(say("refund?"));
    const details = root.addNode(defaultSimulationNode(), "Asks for details");
    details.addNode(root, "Starts over");
    details.addNode(
      new SimulationNode(say("bye"), { terminal: true }),
      "Confirms the refund",
    );
    return root;
  };

  /** A model that takes these edges, one for each reply. */
  const routing = (edges: (number | null)[], completeAfter = Infinity) => {
    const fake = new FakeModel("fake");
    fake.completeAfter = completeAfter;
    const generate = fake.generate.bind(fake);
    let next = 0;
    fake.generate = (prompt) => {
      if (prompt.includes("You are routing")) fake.edge = edges[next++] ?? null;
      return generate(prompt);
    };
    return fake;
  };

  /** Has a new simulator for every step, and sends everything as JSON. */
  const drive = async (options: object, args: object) => {
    let step: SimulationStep | undefined;
    const threadIds = new Set<string>();
    for (;;) {
      const sent = step && JSON.parse(JSON.stringify(step));
      step = await new ConversationSimulator(options).nextTurn({
        golden: golden(),
        ...args,
        state: sent?.state,
        turns: sent && [
          ...sent.turns,
          { role: "assistant", content: `re: ${sent.turns.at(-1).content}` },
        ],
      });
      threadIds.add(step.state.threadId);
      if (step.completed) {
        expect(threadIds.size).toBe(1);
        return step.turns;
      }
      expect(step.awaitingReply).toBe(true);
    }
  };

  test.each<[string, object, () => object, () => FakeModel, number]>([
    ["the turn limit", {}, () => ({}), () => routing([]), 3],
    [
      "the expected outcome",
      { expectedOutcome: "Refunded." },
      () => ({}),
      () => routing([], 2),
      9,
    ],
    [
      "a terminal node",
      {},
      () => ({ simulationGraph: routed() }),
      () => routing([1, 1, 1, 2]),
      9,
    ],
    [
      "the turn limit in a graph",
      {},
      () => ({ simulationGraph: routed() }),
      () => routing([null, 1]),
      4,
    ],
    [
      "maxVisits",
      {},
      () => ({
        simulationGraph: new SimulationNode(say("hello?"), { maxVisits: 2 }),
      }),
      () => routing([]),
      5,
    ],
    [
      "a stoppingController",
      {},
      () => ({
        stoppingController: ({
          simulatedUserTurns,
        }: {
          simulatedUserTurns: number;
        }) => (simulatedUserTurns === 2 ? end() : proceed()),
      }),
      () => routing([]),
      5,
    ],
    [
      "turns that the agent spoke last in",
      { turns: [hi, hello] },
      () => ({ simulationGraph: routed() }),
      () => routing([1]),
      3,
    ],
    [
      "turns that the user spoke last in",
      { turns: [hi] },
      () => ({ simulationGraph: routed() }),
      () => routing([1]),
      2,
    ],
  ])(
    "has the same conversation as simulate, with %s",
    async (_, extra, options, createModel, maxUserSimulations) => {
      const { turns } = await simulate(
        { ...options(), simulatorModel: createModel() },
        { conversationalGoldens: [golden(extra)], maxUserSimulations },
      );
      const driven = await drive(
        { ...options(), simulatorModel: createModel() },
        { golden: golden(extra), maxUserSimulations },
      );
      const said = (all: Turn[]) =>
        all.map(({ role, content }) => [role, content]);
      expect(said(driven)).toEqual(said(turns));
    },
  );

  test("a retry simulates nothing new", async () => {
    const simulator = new ConversationSimulator({ simulatorModel: model });
    const first = await simulator.nextTurn({
      golden: golden(),
      maxUserSimulations: 1,
    });
    const calls = model.prompts.length;
    const retried = await simulator.nextTurn({
      golden: golden(),
      turns: first.turns,
      state: first.state,
      maxUserSimulations: 1,
    });
    expect(retried).toEqual(first);
    expect(model.prompts).toHaveLength(calls);
  });

  test("its arguments aren't changed", async () => {
    const given = golden({ turns: [hi, hello] });
    const simulator = new ConversationSimulator({ simulatorModel: model });
    const { state, ...first } = await simulator.nextTurn({ golden: given });
    const turns = [...first.turns, hello];
    const before = structuredClone(state);
    await simulator.nextTurn({ golden: given, turns, state });
    expect(given.turns).toHaveLength(2);
    expect(turns).toHaveLength(4);
    expect(state).toEqual(before);
  });

  test("turns that were sent as JSON keep their tool calls", async () => {
    const simulator = new ConversationSimulator({ simulatorModel: model });
    const { turns, state } = await simulator.nextTurn({ golden: golden() });
    const toolsCalled = [new ToolCall({ name: "lookup" })];
    turns.push(new Turn({ role: "assistant", content: "ok", toolsCalled }));
    const next = await simulator.nextTurn({
      golden: golden(),
      state,
      turns: JSON.parse(JSON.stringify(turns)),
    });
    expect(next.turns[1].toolsCalled?.[0]).toBeInstanceOf(ToolCall);
  });

  test("a model that can't see is refused goldens with images", async () => {
    const scenario = `Asks about ${new MLLMImage({ url: "https://x/y.png" })}`;
    await expect(
      new ConversationSimulator({ simulatorModel: model }).nextTurn({
        golden: golden({ scenario }),
      }),
    ).rejects.toThrow("can't read the images");
  });

  test("a state from another graph is rejected", async () => {
    await expect(
      new ConversationSimulator({ simulatorModel: model }).nextTurn({
        golden: golden(),
        turns: [],
        state: {
          threadId: "t",
          simulatedUserTurns: 0,
          node: 3,
          nodeVisits: {},
          endsAfterReply: false,
        },
      }),
    ).rejects.toThrow("doesn't match the simulation graph");
  });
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

  test("the run has a name, and keeps it", async () => {
    const { conversations } = await simulate({}, { stream: true });
    await evaluateAll(conversations);
    const [{ identifier }] = bodiesTo("/v1/test-run/stream");
    expect(identifier).toMatch(/^Deepeval Run \w{3} \d+ \d+:\d\d [ap]m$/);
    expect(bodiesTo("/complete")[0].identifier).toBe(identifier);
  });

  test("it stops listening for signals once the run has ended", async () => {
    const before = process.listenerCount("SIGINT");
    const { conversations } = await simulate({}, { stream: true });
    expect(process.listenerCount("SIGINT")).toBe(before + 1);
    await evaluateAll(conversations);
    expect(process.listenerCount("SIGINT")).toBe(before);
  });

  test("Ctrl+C during the evaluation can still cancel the run", async () => {
    const before = process.listenerCount("SIGINT");
    const { conversations } = await simulate({}, { stream: true });
    let during = 0;
    class Listens extends Polite {
      async classify() {
        during = process.listenerCount("SIGINT");
        return "yes";
      }
    }
    await evaluate(conversations, [], {
      classifiers: [new Listens()],
      displayConfig: { showIndicator: false, printResults: false },
      cacheConfig: { useCache: false, writeCache: false },
    });
    expect(during).toBe(before + 1);
    expect(process.listenerCount("SIGINT")).toBe(before);
  });

  test("a run nothing evaluates ends, and later simulations get another", async () => {
    jest.useFakeTimers();
    try {
      await simulate({}, { stream: true });
      await jest.advanceTimersByTimeAsync(9 * 60_000);
      expect(bodiesTo("/cancel")).toHaveLength(0);
      await jest.advanceTimersByTimeAsync(2 * 60_000);
      expect(bodiesTo("/cancel")).toHaveLength(1);
      const { conversations } = await simulate({}, { stream: true });
      expect(bodiesTo("/v1/test-run/stream")).toHaveLength(2);
      await evaluateAll(conversations);
    } finally {
      jest.useRealTimers();
    }
  });

  test("a turn that can't be streamed doesn't stop the simulation", async () => {
    const modelCallback = async () =>
      new Turn({
        role: "assistant",
        content: "ok",
        toolsCalled: [
          new ToolCall({ name: "t", inputParameters: "{}" as never }),
        ],
      });
    const { turns } = await simulate({ modelCallback }, { stream: true });
    expect(turns).toHaveLength(4);
    // Leaves no run open for the next test.
    process.emit("beforeExit", 0);
    await new Promise((resolve) => setTimeout(resolve, 10));
  });

  test("a conversation that's evaluated twice is two test cases", async () => {
    const { conversations } = await simulate({}, { stream: true });
    await evaluateAll([conversations[0], conversations[0]]);
    expect(new Set(bodiesTo("/complete")[0].testCaseUuids).size).toBe(2);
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
