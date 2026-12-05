// Conversations where the assistant speaks first (a port of Python's
// tests/test_metrics/test_assistant_first_user_task.py, #3825).
//
// `getUnitInteractions` keeps a leading assistant turn (e.g. a greeting) in
// the same unit as the user request that follows it. Tool Use and the MCP
// metrics read user messages from the start of the unit and stopped at the
// first non-user turn, so the greeting left the user task empty, and the MCP
// metrics listed the user request as "Agent's response to user". Goal Accuracy
// read steps from every turn after the first, so a second leading assistant
// turn was scored as a step.

import { describe, expect, it } from "@jest/globals";
import type { ZodType } from "zod";
import {
  GoalAccuracyMetric,
  ToolUseMetric,
  getUnitInteractions,
  splitUserTurns,
} from "@/metrics";
import { getTasks } from "@/metrics/mcp/utils";
import { DeepEvalBaseLLM, type GenerationResult } from "@/models";
import { ConversationalTestCase, ToolCall, Turn } from "@/test-case";

/** Records every prompt and answers any schema with a passing score. */
class RecordingLLM extends DeepEvalBaseLLM {
  prompts: string[] = [];

  constructor() {
    super("recording-llm");
  }

  async generate<T = string>(
    prompt: string,
    _schema?: ZodType<T>,
  ): Promise<GenerationResult<T>> {
    this.prompts.push(prompt);
    return { output: { score: 1, reason: "ok" } as T, cost: 0 };
  }

  getModelName(): string {
    return "recording-llm";
  }
}

const GREETING = new Turn({
  role: "assistant",
  content: "Hi! How can I help?",
});
const INTRO = new Turn({
  role: "assistant",
  content: "I can book flights and hotels.",
});
const REQUEST = new Turn({
  role: "user",
  content: "Book me a flight to Delhi on Friday.",
});
const SECOND = new Turn({ role: "user", content: "Window seat please." });
const REPLY = new Turn({
  role: "assistant",
  content: "Done, booked for Friday 9:40.",
});
const FOLLOW_UP = new Turn({ role: "assistant", content: "Anything else?" });

type GoalSteps = { user_goal: string; steps_taken: string[] };
type UserInputAndTools = { user_messages: string; assistant_messages: string };

const goalAndStepsTaken = (turns: Turn[]): GoalSteps[] =>
  (
    new GoalAccuracyMetric({
      model: new RecordingLLM(),
      evalMode: "llm",
    }) as unknown as { goalAndStepsTaken(u: Turn[][]): GoalSteps[] }
  ).goalAndStepsTaken(getUnitInteractions(turns));

const userInputAndTurns = (turns: Turn[]): UserInputAndTools[] =>
  (
    new ToolUseMetric({
      availableTools: [new ToolCall({ name: "book_flight" })],
      model: new RecordingLLM(),
      evalMode: "llm",
    }) as unknown as {
      getUserInputAndTurns(u: Turn[][]): UserInputAndTools[];
    }
  ).getUserInputAndTurns(getUnitInteractions(turns));

describe("splitUserTurns", () => {
  it("skips leading assistant turns", () => {
    expect(splitUserTurns([GREETING, REQUEST, REPLY])).toEqual([
      [REQUEST],
      [REPLY],
    ]);
  });

  it("keeps user-first units unchanged", () => {
    expect(splitUserTurns([REQUEST, SECOND, REPLY])).toEqual([
      [REQUEST, SECOND],
      [REPLY],
    ]);
  });

  it("returns nothing without a user turn", () => {
    expect(splitUserTurns([GREETING, REPLY])).toEqual([[], []]);
  });
});

describe("ToolUseMetric", () => {
  it.each([
    ["user first", [REQUEST, REPLY]],
    ["assistant first", [GREETING, REQUEST, REPLY]],
  ])("keeps the user messages (%s)", (_, turns) => {
    const [task, ...rest] = userInputAndTurns(turns);
    expect(rest).toHaveLength(0);
    expect(task.user_messages).toBe(`${REQUEST.content} \n`);
    expect(task.assistant_messages).toBe(`${REPLY.content} \n`);
  });

  it("sends the user request to the judge", async () => {
    const judge = new RecordingLLM();
    const metric = new ToolUseMetric({
      availableTools: [new ToolCall({ name: "book_flight" })],
      model: judge,
      evalMode: "llm",
      showIndicator: false,
    });
    await metric.measure(
      new ConversationalTestCase({ turns: [GREETING, REQUEST, REPLY] }),
    );
    expect(judge.prompts.length).toBeGreaterThan(0);
    expect(judge.prompts.some((p) => p.includes(REQUEST.content))).toBe(true);
  });
});

describe("MCP getTasks", () => {
  it("keeps the task and doesn't label the user as the agent", () => {
    const tasks = getTasks(
      getUnitInteractions([GREETING, REQUEST, REPLY, FOLLOW_UP]),
    );
    expect(tasks).toEqual([
      {
        task: `${REQUEST.content}\n`,
        steps_taken: [
          `Agent's response to user: \n${REPLY.content}`,
          `Agent's response to user: \n${FOLLOW_UP.content}`,
        ],
      },
    ]);
  });

  it("doesn't list consecutive user turns as agent responses", () => {
    const tasks = getTasks(
      getUnitInteractions([REQUEST, SECOND, REPLY, FOLLOW_UP]),
    );
    expect(tasks).toEqual([
      {
        task: `${REQUEST.content}\n${SECOND.content}\n`,
        steps_taken: [
          `Agent's response to user: \n${REPLY.content}`,
          `Agent's response to user: \n${FOLLOW_UP.content}`,
        ],
      },
    ]);
  });
});

describe("GoalAccuracyMetric", () => {
  it.each([
    ["user first", [REQUEST, REPLY]],
    ["assistant first", [GREETING, REQUEST, REPLY]],
    ["two assistant turns first", [GREETING, INTRO, REQUEST, REPLY]],
  ])("keeps the user goal and only the reply as a step (%s)", (_, turns) => {
    const [goal, ...rest] = goalAndStepsTaken(turns);
    expect(rest).toHaveLength(0);
    expect(goal.user_goal).toBe(`User messages: \n${REQUEST.content}\n`);
    expect(goal.steps_taken).toHaveLength(1);
    expect(goal.steps_taken[0]).toContain(REPLY.content);
    expect(goal.steps_taken[0]).not.toContain(GREETING.content);
    expect(goal.steps_taken[0]).not.toContain(INTRO.content);
  });

  it("splits several units after leading assistant turns", () => {
    const secondRequest = new Turn({
      role: "user",
      content: "And a hotel near the airport.",
    });
    const secondReply = new Turn({
      role: "assistant",
      content: "Booked the Airport Inn.",
    });
    const goals = goalAndStepsTaken([
      GREETING,
      INTRO,
      REQUEST,
      REPLY,
      secondRequest,
      secondReply,
    ]);
    expect(goals.map((g) => g.user_goal)).toEqual([
      `User messages: \n${REQUEST.content}\n`,
      `User messages: \n${secondRequest.content}\n`,
    ]);
  });

  it("sends the user request to the judge", async () => {
    const judge = new RecordingLLM();
    const metric = new GoalAccuracyMetric({
      model: judge,
      evalMode: "llm",
      showIndicator: false,
    });
    await metric.measure(
      new ConversationalTestCase({ turns: [GREETING, REQUEST, REPLY] }),
    );
    expect(judge.prompts.some((p) => p.includes(REQUEST.content))).toBe(true);
  });
});
