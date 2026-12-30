import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  AnnotationType,
  addQueueItems,
  annotateQueueItem,
  getQueueIngestionTask,
  listAnnotations,
  sendAnnotation,
  updateQueueIngestionTask,
} from "@/annotation";
import { Api } from "@/confident/api";
import { ConversationalGolden, EvaluationDataset, Golden } from "@/dataset";
import { Prompt } from "@/prompt";

const send = jest.spyOn(Api.prototype, "sendRequest");
let routes: Record<string, unknown>;

/** The method, path, body and query of the last request. */
const last = () => {
  const [method, url, body, query] = send.mock.calls.at(-1)!;
  // What `undefined` leaves out is left out of the request too.
  return JSON.parse(JSON.stringify({ call: `${method} ${url}`, body, query }));
};

beforeEach(() => {
  process.env.CONFIDENT_API_KEY = "key";
  process.env.DEEPEVAL_FILE_SYSTEM = "READ_ONLY";
  routes = {
    "GET /v2/prompts": {
      prompts: [
        { id: "p0", alias: "Support" },
        { id: "p1", alias: "support" },
      ],
    },
    "GET /v2/datasets": { datasets: [{ id: "d1", alias: "goldens" }] },
    "GET /v2/prompts/p1/branches": {
      branches: [
        { id: "b0", name: "main" },
        { id: "b1", name: "short" },
      ],
    },
  };
  send.mockReset();
  send.mockImplementation(async (...request) => {
    const [method, endpoint, , , , urlParams = {}] = request;
    const url = endpoint.replace(/:(\w+)/g, (_, name) => urlParams[name]);
    return { data: routes[`${method} ${url}`] ?? { id: "new" } };
  });
  jest.spyOn(console, "log").mockImplementation(() => {});
});
afterEach(() => jest.useRealTimers());
afterAll(() => {
  delete process.env.CONFIDENT_API_KEY;
  delete process.env.DEEPEVAL_FILE_SYSTEM;
});

const prompt = () => new Prompt({ alias: "support" });

describe("prompts", () => {
  test("an alias must match exactly", async () => {
    await prompt().setLabel("needs review", "00.00.01");
    expect(last()).toEqual({
      call: "PUT /v2/prompts/p1/labels/needs%20review",
      body: { version: "00.00.01" },
    });
    await expect(new Prompt({ alias: "SUPPORT" }).listLabels()).rejects.toThrow(
      "No prompt with alias 'SUPPORT' exists",
    );
    await expect(new Prompt().listLabels()).rejects.toThrow("alias is not set");
  });

  test("an empty id never reaches another endpoint", async () => {
    await expect(prompt().deleteLabel("")).rejects.toThrow("'label'");
    expect(send.mock.calls.map(([method]) => method)).toEqual(["GET"]);
  });

  test("a pull request names its branches by id", async () => {
    const id = await prompt().createPullRequest({
      title: "Shorter",
      sourceBranch: "short",
    });
    expect(id).toBe("new");
    expect(last()).toEqual({
      call: "POST /v2/prompts/p1/pull-requests",
      body: { title: "Shorter", sourceBranchId: "b1", targetBranchId: "b0" },
    });
    await expect(prompt().mergeBranch("gone")).rejects.toThrow(
      "No branch 'gone' exists",
    );
  });

  test("a null description is sent, and a missing one isn't", async () => {
    await prompt().updatePullRequest("pr", { title: "a", description: null });
    expect(last().body).toEqual({ title: "a", description: null });
    await prompt().updatePullRequest("pr", { title: "a" });
    expect(last().body).toEqual({ title: "a" });
  });

  test("changing part of an action keeps its name", async () => {
    const action = {
      id: "a1",
      enabled: true,
      trigger: ["COMMIT"],
      evalTask: { name: "Nightly", datasetId: "d1" },
    };
    routes["GET /v2/prompts/p1/prompt-actions"] = { promptActions: [action] };
    routes["PUT /v2/prompts/p1/prompt-actions/a1"] = action;
    const updated = await prompt().updateAction("a1", {
      evaluatorCollection: null,
    });
    expect(last().body).toEqual({
      evalTask: { name: "Nightly", evaluatorCollectionId: null },
    });
    expect(updated).toMatchObject({ name: "Nightly", triggers: ["COMMIT"] });
    await prompt().updateAction("a1", { enabled: false });
    expect(last().body).toEqual({ enabled: false });
  });

  test("a renamed prompt keeps refreshing, under its new alias", async () => {
    jest.useFakeTimers();
    const pulled = { type: "TEXT", text: "one", hash: "h" };
    routes["GET /v1/prompts/support/commits/latest"] = pulled;
    routes["GET /v1/prompts/help/commits/latest"] = { ...pulled, text: "two" };
    const renamed = prompt();
    await renamed.pull({ refresh: 60, defaultToCache: false });
    await renamed.rename("help");
    expect(renamed.alias).toBe("help");
    await jest.advanceTimersByTimeAsync(60_000);
    expect(renamed.interpolate()).toBe("two");
    // Later pulls by the old alias don't get the saved copy.
    send.mockClear();
    await prompt().pull({ refresh: 0 });
    expect(send).toHaveBeenCalledTimes(1);
    // Stops the background fetches.
    await renamed.pull({ refresh: 0 });
  });

  test("what's pushed under another alias isn't refreshed away", async () => {
    jest.useFakeTimers();
    const pulled = { type: "TEXT", text: "one", hash: "h" };
    routes["GET /v1/prompts/support/commits/latest"] = pulled;
    const copy = prompt();
    await copy.pull({ refresh: 60, defaultToCache: false });
    copy.alias = "help";
    await copy.push({ text: "two" });
    await jest.advanceTimersByTimeAsync(60_000);
    expect(copy.interpolate()).toBe("two");
  });

  test("load() reads text and messages", async () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "prompts-"));
    const write = (name: string, content: string) => {
      fs.writeFileSync(path.join(directory, name), content);
      return path.join(directory, name);
    };
    const messages = [{ role: "user", content: "Hi {name}" }];
    const loaded = new Prompt();

    await loaded.load(write("greet.json", JSON.stringify({ messages })), {
      messagesKey: "messages",
    });
    expect(loaded.alias).toBe("greet");
    expect(loaded.interpolate({ name: "Jo" })).toEqual([
      { role: "user", content: "Hi Jo" },
    ]);
    expect(
      await loaded.load(write("list.json", JSON.stringify(messages))),
    ).toEqual(messages);
    expect(await loaded.load(write("text.txt", "Hello"))).toBe("Hello");
    expect(loaded.interpolate()).toBe("Hello");
    await expect(
      loaded.load(write("object.json", JSON.stringify({ messages }))),
    ).rejects.toThrow("messagesKey");
    await expect(loaded.load("prompt.md")).rejects.toThrow("Only .json");
  });
});

describe("datasets", () => {
  const dataset = new EvaluationDataset();
  const target = { alias: "goldens" };

  test("pushGolden sets the golden's id", async () => {
    const golden = new Golden({ input: "i", name: "local" });
    await dataset.pushGolden({ golden, ...target });
    expect(golden.id).toBe("new");
    expect(last()).toEqual({
      call: "POST /v2/datasets/d1/goldens",
      body: { golden: { input: "i", finalized: true } },
    });
  });

  test("getGolden tells the two kinds apart", async () => {
    routes["GET /v2/datasets/d1/goldens/g"] = { id: "g", scenario: "s" };
    expect(
      await dataset.getGolden({ goldenId: "g", ...target }),
    ).toBeInstanceOf(ConversationalGolden);
  });

  test("a call needs one dataset, given one way", async () => {
    await expect(dataset.listIngestionTasks()).rejects.toThrow(
      "pull the dataset",
    );
    await expect(
      dataset.listIngestionTasks({ ...target, datasetId: "d1" }),
    ).rejects.toThrow("not both");
  });

  test("runEvaluation spells out how outputs are generated", async () => {
    await dataset.runEvaluation({
      datasetId: "d1",
      evaluatorCollection: "Support",
      generationConfig: { maxConcurrent: 4 },
    });
    expect(last()).toEqual({
      call: "POST /v2/datasets/d1/run",
      body: { evaluatorCollection: "Support", maxConcurrentGeneration: 4 },
    });
  });

  test("ingestion tasks go out flat and come back grouped", async () => {
    const goldenConfig = {
      tags: ["production"],
      interruption: {
        every: [2, 3] as [number, number],
        overlap: "insist" as const,
      },
    };
    await dataset.createIngestionTask({
      ...target,
      name: "Chats",
      dataModel: "TRACE",
      include: ["input"],
      goldenConfig,
      assignmentConfig: { reviewerEmails: ["ana@example.com"] },
    });
    const { body } = last();
    expect(body).toMatchObject({
      name: "Chats",
      includeInput: true,
      includeTurns: false,
      tags: ["production"],
      interruptionMinTurns: 2,
      interruptionMaxTurns: 3,
      interruptionOverlap: "INSIST",
      reviewerEmails: ["ana@example.com"],
    });
    expect(body).not.toHaveProperty("goldenConfig");

    routes["GET /v2/datasets/d1/dataset-ingestion-tasks/t"] = {
      ...body,
      reviewers: [{ email: "ana@example.com" }],
    };
    expect(
      await dataset.getIngestionTask({ taskId: "t", ...target }),
    ).toMatchObject({
      include: ["input"],
      goldenConfig,
      assignmentConfig: { reviewerEmails: ["ana@example.com"] },
    });
  });

  test("an update sends only what changes, and null to clear", async () => {
    await dataset.updateIngestionTask({
      taskId: "t",
      ...target,
      maxGoldens: null,
      goldenConfig: { interruption: null },
    });
    expect(last().body).toEqual({
      maxGoldens: null,
      interruptionMinTurns: null,
      interruptionMaxTurns: null,
      interruptionOverlap: null,
    });
    await expect(
      dataset.updateIngestionTask({
        taskId: "t",
        ...target,
        goldenConfig: { interruption: { every: 0 } },
      }),
    ).rejects.toThrow("Invalid interruption cadence");
  });
});

describe("annotations", () => {
  test("a star rating isn't taken for a thumb", async () => {
    const rate = (extra: object) =>
      sendAnnotation({ traceUuid: "t", ...extra });
    await rate({ rating: 1, fieldType: "FIVE_STAR_RATING" });
    expect(send.mock.calls.at(-1)![2]).toMatchObject({
      fieldType: "FIVE_STAR_RATING",
      value: 1,
    });
    await expect(
      rate({ rating: 1, fieldType: "TEXT" as never }),
    ).rejects.toThrow("Pass 'value'");
  });

  test("a rating is sent as a value", async () => {
    await sendAnnotation({ traceUuid: "t", rating: 1 });
    expect(last()).toEqual({
      call: "POST /v2/annotations",
      body: { traceUuid: "t", fieldType: "THUMBS_RATING", value: true },
    });
    await sendAnnotation({
      threadId: "t",
      rating: 4,
      type: AnnotationType.FIVE_STAR_RATING,
    });
    expect(last().body).toMatchObject({
      fieldType: "FIVE_STAR_RATING",
      value: 4,
    });
  });

  test("a value can be false, but not missing or doubled", async () => {
    await sendAnnotation({ spanUuid: "s", name: "Helpful", value: false });
    expect(last().body).toEqual({
      spanUuid: "s",
      name: "Helpful",
      value: false,
    });
    await expect(sendAnnotation({ spanUuid: "s" })).rejects.toThrow("Either");
    await expect(
      sendAnnotation({ spanUuid: "s", value: 1, rating: 1 }),
    ).rejects.toThrow("Only one");
    await expect(sendAnnotation({ spanUuid: "s", rating: 3 })).rejects.toThrow(
      "either 0 or 1",
    );
  });

  test("lists are filtered by query", async () => {
    await listAnnotations({ sortBy: "rating", ascending: true });
    expect(last()).toEqual({
      call: "GET /v2/annotations",
      query: { sortBy: "rating", ascending: true },
    });
  });

  test("queues take one kind of item per call", async () => {
    routes["POST /v2/annotation-queues/q/items"] = { ids: ["i"] };
    expect(await addQueueItems("q", { threadIds: ["t"] })).toEqual(["i"]);
    await expect(addQueueItems("q", {})).rejects.toThrow("exactly one");
    await annotateQueueItem("q", "i", { annotations: [{ value: true }] });
    expect(last()).toEqual({
      call: "POST /v2/annotation-queues/q/items/i/annotate",
      body: { annotations: [{ value: true }] },
    });
  });

  test("queue ingestion tasks can move to another queue", async () => {
    await updateQueueIngestionTask("q", "t", {
      moveToQueueId: "q2",
      maxItems: null,
    });
    expect(last().body).toEqual({
      newAnnotationQueueId: "q2",
      maxItems: null,
    });
    routes["GET /v2/annotation-queues/q/queue-ingestion-tasks/t"] = {
      id: "t",
      assignmentStrategy: "RANDOM",
      reviewers: [],
    };
    expect(await getQueueIngestionTask("q", "t")).toEqual({
      id: "t",
      reviewers: [],
      assignmentConfig: { strategy: "RANDOM", reviewerEmails: [] },
    });
  });
});
