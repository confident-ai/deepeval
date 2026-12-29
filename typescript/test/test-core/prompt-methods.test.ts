import { sendAnnotation } from "@/annotation";
import { Api } from "@/confident/api";
import { EvaluationDataset } from "@/dataset";
import { Prompt } from "@/prompt";
import { interpolateText } from "@/prompt/utils";

const send = jest.spyOn(Api.prototype, "sendRequest");

beforeEach(() => {
  process.env.CONFIDENT_API_KEY = "key";
  process.env.DEEPEVAL_FILE_SYSTEM = "READ_ONLY";
  send.mockReset();
  jest.spyOn(console, "log").mockImplementation(() => {});
});
afterAll(() => {
  delete process.env.CONFIDENT_API_KEY;
  delete process.env.DEEPEVAL_FILE_SYSTEM;
});

describe("interpolateText", () => {
  test.each([
    ["FSTRING", "Hi {name}, {0}"],
    ["MUSTACHE", "Hi {{name}}, {0}"],
    ["MUSTACHE_WITH_SPACE", "Hi {{ name }}, {0}"],
    ["DOLLAR_BRACKETS", "Hi ${name}, {0}"],
  ])("%s fills in variables, and throws for a missing one", (type, text) => {
    expect(interpolateText(type, text, { name: "Jo" })).toBe("Hi Jo, {0}");
    expect(interpolateText(type, text, { name: 0 })).toBe("Hi 0, {0}");
    expect(() => interpolateText(type, text, {})).toThrow(
      "Missing variable in template: name",
    );
  });

  test("JINJA renders the template, without escaping it", () => {
    const text = "{% for x in items %}<{{ x }}>{% endfor %}";
    expect(interpolateText("JINJA", text, { items: ["a", "b&"] })).toBe(
      "<a><b&>",
    );
  });
});

describe("versions", () => {
  test("createVersion takes a hash, and updates the Prompt", async () => {
    send.mockResolvedValue({ data: { version: "00.00.02", hash: "abc" } });
    const prompt = new Prompt({ alias: "a" });
    expect(await prompt.createVersion({ hash: "abc" })).toBe("00.00.02");
    expect(send.mock.calls[0][2]).toEqual({ hash: "abc" });
    expect(prompt.version).toBe("00.00.02");
    expect(prompt.hash).toBe("abc");
    await prompt.createVersion({ commit: "old-name" });
    expect(send.mock.calls[1][2]).toEqual({ hash: "old-name" });
  });

  test("releasing another commit doesn't change which one the Prompt holds", async () => {
    send.mockResolvedValueOnce({ data: { hash: "a", text: "A" } });
    const prompt = new Prompt({ alias: "p" });
    await prompt.pull({ refresh: 0, defaultToCache: false });
    send.mockResolvedValueOnce({ data: { version: "00.00.03", hash: "b" } });
    expect(await prompt.createVersion({ hash: "b" })).toBe("00.00.03");
    expect(prompt).toMatchObject({ hash: "a", version: null });
    send.mockResolvedValueOnce({ data: { version: "00.00.04", hash: "a" } });
    await prompt.createVersion();
    expect(prompt).toMatchObject({ hash: "a", version: "00.00.04" });
  });

  test("getVersions is empty when there are none", async () => {
    send.mockResolvedValue({ data: {} });
    expect(await new Prompt({ alias: "a" }).getVersions()).toEqual([]);
  });

  test("a new dataset version's id isn't taken for the dataset's", async () => {
    send.mockImplementation(async (method) =>
      method === "GET"
        ? { data: { datasets: [{ id: "other-id", alias: "another" }] } }
        : { data: { id: "version-id", version: "1" } },
    );
    const dataset = new EvaluationDataset();
    const fields = dataset as unknown as { _id: string; _alias: string };
    fields._id = "dataset-id";
    fields._alias = "a";
    await dataset.createVersion({ alias: "a" });
    expect(fields._id).toBe("dataset-id");
    await dataset.createVersion({ alias: "another" });
    expect(fields._id).toBe("other-id");
  });
});

test("sendAnnotation returns the annotation's id", async () => {
  send.mockResolvedValue({ data: { id: "annotation-id" } });
  expect(await sendAnnotation({ rating: 1, traceUuid: "t" })).toBe(
    "annotation-id",
  );
});
