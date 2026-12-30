import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import axios from "axios";
import { outputSchemaToJsonSchema, type Prompt as PromptType } from "@/prompt";

jest.mock("axios");

const request = axios as unknown as jest.Mock;
const isAxiosError = axios.isAxiosError as unknown as jest.Mock;

const FILE = path.join(".deepeval", ".deepeval-prompt-cache-ts.json");
const originalCwd = process.cwd();
const originalEnv = { ...process.env };
let directory: string;
let Prompt: typeof PromptType;

/** A fresh copy of the module, as a new process would have. */
function startProcess(): void {
  jest.resetModules();
  jest.doMock("axios", () => axios);
  Prompt = require("@/prompt").Prompt;
}

function respondWith(text: string, extra: Record<string, unknown> = {}): void {
  request.mockImplementation(async () => ({
    status: 200,
    data: {
      data: {
        id: "id",
        hash: `hash-of-${text}`,
        text,
        type: "TEXT",
        interpolationType: "FSTRING",
        ...extra,
      },
    },
  }));
}

function failWith(status?: number): void {
  request.mockImplementation(async () => {
    throw Object.assign(new Error("request failed"), {
      fromAxios: true,
      response: status
        ? { status, data: { error: `status ${status}` } }
        : undefined,
    });
  });
}

const advance = (seconds: number) =>
  jest.advanceTimersByTimeAsync(seconds * 1000);

beforeEach(() => {
  jest.useFakeTimers();
  directory = fs.mkdtempSync(path.join(os.tmpdir(), "prompt-pull-"));
  process.chdir(directory);
  process.env.CONFIDENT_API_KEY = "confident_us_test";
  delete process.env.DEEPEVAL_FILE_SYSTEM;
  request.mockReset();
  isAxiosError.mockImplementation((error) => error?.fromAxios === true);
  jest.spyOn(console, "log").mockImplementation(() => {});
  jest.spyOn(console, "warn").mockImplementation(() => {});
  startProcess();
  respondWith("one");
});

afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
  process.chdir(originalCwd);
  process.env = { ...originalEnv };
  fs.rmSync(directory, { recursive: true, force: true });
});

test("outputSchemaToJsonSchema is exported from deepeval/prompt", () => {
  expect(
    outputSchemaToJsonSchema({
      fields: [{ id: "1", name: "answer", type: "STRING", required: true }],
    }),
  ).toEqual({
    type: "object",
    properties: { answer: { type: "string" } },
    required: ["answer"],
    additionalProperties: false,
  });
});

describe("what a pull requests", () => {
  test("the branch is sent as `branch`", async () => {
    await new Prompt({ alias: "a" }).pull({ branch: "short" });
    expect(request.mock.calls[0][0].url).toMatch(
      /\/v1\/prompts\/a\/commits\/latest$/,
    );
    expect(request.mock.calls[0][0].params).toEqual({ branch: "short" });
  });

  test("the Prompt's own branch is used when none is passed", async () => {
    await new Prompt({ alias: "a", branch: "own" }).pull();
    expect(request.mock.calls[0][0].params).toEqual({ branch: "own" });
  });

  test("a negative refresh is rejected", async () => {
    await expect(
      new Prompt({ alias: "a" }).pull({ refresh: -1 }),
    ).rejects.toThrow();
  });
});

describe("saved copies", () => {
  test("a second pull doesn't call the API", async () => {
    const first = await new Prompt({ alias: "a" }).pull();
    const prompt = new Prompt({ alias: "a" });
    expect(await prompt.pull()).toEqual(first);
    expect(prompt.interpolate()).toBe("one");
    expect(prompt.hash).toBe("hash-of-one");
    expect(request).toHaveBeenCalledTimes(1);
  });

  test("they outlast the process", async () => {
    await new Prompt({ alias: "a" }).pull({ label: "production" });
    startProcess();
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull({ label: "production" });
    expect(prompt.textTemplate).toBe("one");
    expect(request).toHaveBeenCalledTimes(1);
  });

  test("each version, label, commit and branch has its own", async () => {
    const pulls = [
      {},
      { version: "x" },
      { label: "x" },
      { hash: "x" },
      { branch: "x" },
      { hash: "x", branch: "x" },
    ];
    for (const options of pulls) await new Prompt({ alias: "a" }).pull(options);
    await new Prompt({ alias: "b" }).pull();
    expect(request).toHaveBeenCalledTimes(pulls.length + 1);
  });

  test("projects don't share them", async () => {
    await new Prompt({ alias: "a", confidentApiKey: "k1" }).pull();
    await new Prompt({ alias: "a", confidentApiKey: "k2" }).pull();
    await new Prompt({ alias: "a", confidentApiKey: "k2" }).pull({
      projectId: "p",
    });
    expect(request).toHaveBeenCalledTimes(3);
    expect(fs.readFileSync(FILE, "utf-8")).not.toMatch(/k1|k2/);
  });

  test("defaultToCache: false always calls the API", async () => {
    const options = { refresh: 0, defaultToCache: false };
    await new Prompt({ alias: "a" }).pull(options);
    respondWith("two");
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull(options);
    expect(prompt.textTemplate).toBe("two");
  });

  test("writeToCache: false saves nothing, unless it's refreshed", async () => {
    await new Prompt({ alias: "a" }).pull({ refresh: 0, writeToCache: false });
    expect(fs.existsSync(FILE)).toBe(false);
    await new Prompt({ alias: "a" }).pull({ writeToCache: false });
    expect(fs.existsSync(FILE)).toBe(true);
    expect(request).toHaveBeenCalledTimes(2);
  });

  test("update() is push(), and says so", async () => {
    await new Prompt({ alias: "a" }).update({ text: "two" });
    expect(request.mock.calls[0][0].data).toMatchObject({ text: "two" });
    expect(console.warn).toHaveBeenCalledWith(
      expect.stringContaining("Use 'push()'"),
    );
  });

  test("changing a pulled prompt doesn't change the saved copy", async () => {
    respondWith("", {
      type: "LIST",
      messages: [{ role: "user", content: "hi" }],
    });
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    prompt.messagesTemplate![0].content = "changed";
    const other = new Prompt({ alias: "a" });
    await other.pull();
    expect(other.messagesTemplate![0].content).toBe("hi");
  });

  test("a corrupted file is ignored", async () => {
    fs.mkdirSync(".deepeval");
    fs.writeFileSync(FILE, "{ nope");
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    expect(prompt.textTemplate).toBe("one");
  });

  test("a read-only filesystem still caches, without a file", async () => {
    process.env.DEEPEVAL_FILE_SYSTEM = "READ_ONLY";
    await new Prompt({ alias: "a" }).pull();
    await new Prompt({ alias: "a" }).pull();
    expect(request).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(".deepeval")).toBe(false);
  });

  test("a push is what the next pull returns", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    respondWith("two");
    await prompt.push({ text: "two" });
    const other = new Prompt({ alias: "a" });
    await other.pull();
    expect(other.textTemplate).toBe("two");
  });
});

describe("when a pull fails", () => {
  const skipCache = { defaultToCache: false, refresh: 0 };

  test.each([[undefined], [503]])(
    "the saved copy is used if the API is down (%s)",
    async (status) => {
      await new Prompt({ alias: "a" }).pull();
      failWith(status);
      const prompt = new Prompt({ alias: "a" });
      await prompt.pull(skipCache);
      expect(prompt.textTemplate).toBe("one");
    },
  );

  test("an error from the API is thrown, not hidden by the copy", async () => {
    await new Prompt({ alias: "a" }).pull();
    failWith(404);
    await expect(new Prompt({ alias: "a" }).pull(skipCache)).rejects.toThrow(
      "status 404",
    );
  });

  test("fallbackToCache: false throws instead of using the copy", async () => {
    await new Prompt({ alias: "a" }).pull();
    failWith(503);
    await expect(
      new Prompt({ alias: "a" }).pull({ ...skipCache, fallbackToCache: false }),
    ).rejects.toThrow("status 503");
  });

  test("it throws if there's no saved copy", async () => {
    failWith();
    await expect(new Prompt({ alias: "a" }).pull()).rejects.toThrow(
      "request failed",
    );
    expect(jest.getTimerCount()).toBe(0);
  });
});

describe("background refresh", () => {
  test("updates the pulled Prompt and the saved copy every 60s", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull({ label: "production" });
    respondWith("two");
    await advance(59);
    expect(prompt.interpolate()).toBe("one");
    await advance(1);
    expect(prompt.interpolate()).toBe("two");
    expect(fs.readFileSync(FILE, "utf-8")).toContain("hash-of-two");
    respondWith("three");
    await advance(60);
    expect(prompt.interpolate()).toBe("three");
  });

  test("a failure doesn't throw, and the next one recovers", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    failWith();
    await advance(60);
    expect(prompt.interpolate()).toBe("one");
    respondWith("two");
    await advance(60);
    expect(prompt.interpolate()).toBe("two");
  });

  test("many Prompts share one fetch, which frequent pulls don't delay", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    const others: PromptType[] = [];
    for (let i = 0; i < 5; i++) {
      await advance(10);
      await prompt.pull();
      others.push(new Prompt({ alias: "a" }));
      await others[i].pull();
    }
    respondWith("two");
    await advance(10);
    expect(request).toHaveBeenCalledTimes(2);
    for (const each of [prompt, ...others])
      expect(each.interpolate()).toBe("two");
  });

  test("refresh sets the interval, and 0 stops it", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull({ refresh: 300 });
    await advance(299);
    expect(request).toHaveBeenCalledTimes(1);
    await advance(1);
    expect(request).toHaveBeenCalledTimes(2);
    await prompt.pull({ refresh: 0 });
    expect(jest.getTimerCount()).toBe(0);
  });

  test("a refresh longer than a timer can wait isn't fired early", async () => {
    await new Prompt({ alias: "a" }).pull({ refresh: 60 * 60 * 24 * 60 });
    await advance(60);
    expect(request).toHaveBeenCalledTimes(1);
  });

  test("an old copy is returned at once, and refreshed at once", async () => {
    await new Prompt({ alias: "a" }).pull();
    startProcess();
    jest.setSystemTime(Date.now() + 24 * 60 * 60 * 1000);
    respondWith("two");
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    expect(prompt.interpolate()).toBe("one");
    await advance(0);
    expect(prompt.interpolate()).toBe("two");
  });

  test("a Prompt follows only what it pulled last", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull({ label: "staging" });
    await prompt.pull({ label: "production" });
    expect(jest.getTimerCount()).toBe(1);
    await advance(60);
    expect(request.mock.calls[2][0].url).toMatch(/labels\/production$/);
    expect(request).toHaveBeenCalledTimes(3);
  });

  test("a push isn't replaced by the label the Prompt came from", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull({ label: "production" });
    await prompt.push({ text: "draft" });
    await advance(120);
    expect(prompt.interpolate()).toBe("draft");
  });

  test("a fetch that started before a push doesn't undo it", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    let finish!: () => void;
    const old = await request();
    request.mockImplementationOnce(
      () => new Promise((resolve) => (finish = () => resolve(old))),
    );
    await advance(60);
    respondWith("two");
    await prompt.push({ text: "two" });
    finish();
    await advance(0);
    expect(prompt.interpolate()).toBe("two");
    const other = new Prompt({ alias: "a" });
    await other.pull();
    expect(other.interpolate()).toBe("two");
  });

  test("a fetch that a later pull overtook doesn't undo it", async () => {
    const prompt = new Prompt({ alias: "a" });
    await prompt.pull();
    let finish!: () => void;
    const old = await request();
    request.mockImplementationOnce(
      () => new Promise((resolve) => (finish = () => resolve(old))),
    );
    await advance(60);
    respondWith("two");
    const later = new Prompt({ alias: "a" });
    await later.pull({ defaultToCache: false });
    finish();
    await advance(0);
    expect(later.interpolate()).toBe("two");
    // The one that was waiting gets the newer copy too.
    expect(prompt.interpolate()).toBe("two");
    const other = new Prompt({ alias: "a" });
    await other.pull();
    expect(other.interpolate()).toBe("two");
  });

  test("a pull that a later one overtook gets the newer copy", async () => {
    let finish!: () => void;
    const old = await request();
    request.mockImplementationOnce(
      () => new Promise((resolve) => (finish = () => resolve(old))),
    );
    const slow = new Prompt({ alias: "a" });
    const pulling = slow.pull();
    respondWith("two");
    await new Prompt({ alias: "a" }).pull();
    finish();
    await pulling;
    expect(slow.interpolate()).toBe("two");
  });

  test("a first pull that a release overtook isn't saved", async () => {
    let finish!: () => void;
    const old = await request();
    request.mockImplementationOnce(
      () => new Promise((resolve) => (finish = () => resolve(old))),
    );
    const pulling = new Prompt({ alias: "a" }).pull({ refresh: 0 });
    respondWith("one", { version: "00.00.01" });
    await new Prompt({ alias: "a" }).createVersion();
    finish();
    await pulling;
    const next = new Prompt({ alias: "a" });
    await next.pull();
    expect(next.version).toBe("00.00.01");
  });
});
