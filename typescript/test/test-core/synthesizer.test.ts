import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import type { ZodObject, ZodType } from "zod";
import { buildProgram } from "@/cli/index";
import { ConversationalGolden, EvaluationDataset, Golden } from "@/dataset";
import { DeepEvalBaseEmbeddingModel, DeepEvalBaseLLM } from "@/models";
import { Evolution, Synthesizer, type SynthesizerOptions } from "@/synthesizer";
import {
  labelChunks,
  mergeAcrossFiles,
  type SourcedContext,
} from "@/synthesizer/chunking/contexts";
import {
  loadTokenizer,
  readDocument,
  splitIntoChunks,
} from "@/synthesizer/chunking/document";

interface FakeOptions {
  /** What the critic gives each input or scenario. */
  score?: number;
  cost?: number | null;
  /** The call that fails, counted from 1. */
  failAt?: number;
}

/** Answers with the shape it's asked for, and counts its calls. */
class FakeLLM extends DeepEvalBaseLLM {
  prompts: string[] = [];
  mostAtOnce = 0;
  private running = 0;

  constructor(private readonly fake: FakeOptions = {}) {
    super("fake");
  }

  getModelName() {
    return "fake";
  }

  async generate<T = string>(prompt: string, schema?: ZodType<T>) {
    const call = this.prompts.push(prompt);
    this.mostAtOnce = Math.max(this.mostAtOnce, ++this.running);
    await new Promise((resolve) => setTimeout(resolve, 1));
    this.running--;
    const { score = 1, cost = 0.5, failAt } = this.fake;
    if (call === failAt) throw new Error("503");
    const output = schema
      ? this.answer(Object.keys((schema as unknown as ZodObject).shape), score)
      : `text ${call}`;
    return { output: output as T, cost };
  }

  private answer(keys: string[], score: number) {
    const known: Record<string, unknown> = {
      data: [1, 2, 3].map((i) => ({
        input: `input ${i}`,
        scenario: `scenario ${i}`,
        used_source_files: ["a.md"],
      })),
      score,
      clarity: 0.5,
      depth: 0.5,
      structure: 1,
      relevance: 1,
    };
    return Object.fromEntries(keys.map((key) => [key, known[key] ?? key]));
  }
}

class FakeEmbeddings extends DeepEvalBaseEmbeddingModel {
  calls = 0;
  constructor(
    private readonly vectorOf: (text: string) => number[] = () => [1, 0],
  ) {
    super();
  }
  async embedTexts(texts: string[]) {
    this.calls++;
    return texts.map(this.vectorOf);
  }
  getModelName() {
    return "fake-embeddings";
  }
}

const setUp = (fake: FakeOptions = {}, options: SynthesizerOptions = {}) => {
  const model = new FakeLLM(fake);
  return { model, synthesizer: new Synthesizer({ model, ...options }) };
};

let directory: string;
beforeEach(() => {
  directory = fs.mkdtempSync(path.join(os.tmpdir(), "synthesizer-"));
  jest.spyOn(console, "log").mockImplementation();
  jest.spyOn(console, "error").mockImplementation();
});
afterEach(() => {
  fs.rmSync(directory, { recursive: true, force: true });
  jest.restoreAllMocks();
});

const write = (name: string, contents: string | Buffer) => {
  const file = path.join(directory, name);
  fs.writeFileSync(file, contents);
  return file;
};

describe("generating from contexts", () => {
  it("makes single-turn goldens, and keeps what they cost", async () => {
    const { model, synthesizer } = setUp();
    const goldens = await synthesizer.generateGoldensFromContexts({
      contexts: [["one", "two"], ["three"]],
      sourceFiles: ["a.md", undefined],
    });

    expect(goldens).toHaveLength(4);
    expect(goldens[0]).toBeInstanceOf(Golden);
    expect(goldens[0].context).toEqual(["one", "two"]);
    expect(goldens[0].expectedOutput).toMatch(/^text/);
    expect(goldens[0].sourceFile).toBe("a.md");
    expect(goldens[0].additionalMetadata).toEqual({
      evolutions: [expect.any(String)],
      synthetic_input_quality: 1,
      context_source_files: ["a.md"],
      used_source_files: ["a.md"],
    });
    expect(goldens[2].sourceFile).toBeUndefined();
    expect(synthesizer.syntheticGoldens).toBe(goldens);
    expect(synthesizer.synthesisCost).toBe(model.prompts.length * 0.5);
  });

  it("makes multi-turn goldens in the style it's given", async () => {
    const { model, synthesizer } = setUp(
      {},
      {
        conversationalStylingConfig: {
          participantRoles: "A nurse and a patient",
          scenarioFormat: "One sentence",
        },
      },
    );
    const goldens = await synthesizer.generateConversationalGoldensFromContexts(
      {
        contexts: [["one"]],
        maxGoldensPerContext: 1,
        includeExpectedOutcome: false,
      },
    );

    expect(goldens).toHaveLength(1);
    expect(goldens[0]).toBeInstanceOf(ConversationalGolden);
    expect(goldens[0].expectedOutcome).toBeUndefined();
    const styled = model.prompts.filter(
      (prompt) =>
        prompt.includes("A nurse and a patient") &&
        prompt.includes("One sentence"),
    );
    // Once to write the scenario, and once after evolving it.
    expect(styled).toHaveLength(2);
  });

  it("rewrites what the critic scores too low", async () => {
    const { model, synthesizer } = setUp(
      { score: 0.2 },
      {
        evolutionConfig: { numEvolutions: 0 },
        filtrationConfig: { maxQualityRetries: 2 },
      },
    );
    const [golden] = await synthesizer.generateGoldensFromContexts({
      contexts: [["one"]],
      maxGoldensPerContext: 1,
      includeExpectedOutput: false,
    });
    expect(golden.input).toBe("rewritten_input");
    expect(golden.additionalMetadata?.synthetic_input_quality).toBe(0.2);
    expect(model.prompts).toHaveLength(5);
  });

  it("never makes more calls at once than allowed", async () => {
    const { model, synthesizer } = setUp({}, { maxConcurrent: 3 });
    await synthesizer.generateGoldensFromContexts({
      contexts: Array.from({ length: 10 }, () => ["one"]),
    });
    expect(model.mostAtOnce).toBe(3);
  });

  it("stops calling the model once a call has failed", async () => {
    const { model, synthesizer } = setUp({ failAt: 3 }, { maxConcurrent: 1 });
    await expect(
      synthesizer.generateGoldensFromContexts({
        contexts: Array.from({ length: 10 }, () => ["one"]),
      }),
    ).rejects.toThrow("503");
    await new Promise((resolve) => setTimeout(resolve, 20));
    // The next one in line may have started before the failure got through.
    expect(model.prompts.length).toBeLessThanOrEqual(4);
    expect(synthesizer.syntheticGoldens).toEqual([]);
  });

  it("doesn't guess a cost it isn't told", async () => {
    const { synthesizer } = setUp({ cost: null });
    await synthesizer.generateGoldensFromContexts({ contexts: [["one"]] });
    expect(synthesizer.synthesisCost).toBeUndefined();
  });
});

describe("generating from scratch and from goldens", () => {
  const stylingConfig = { scenario: "S", task: "T", inputFormat: "F" };

  it("needs to be told what to generate", async () => {
    const { synthesizer } = setUp();
    await expect(
      synthesizer.generateGoldensFromScratch({ numGoldens: 1 }),
    ).rejects.toThrow("`inputFormat` in `stylingConfig` must be set");
  });

  it("only uses evolutions that work without a context", async () => {
    const { synthesizer } = setUp(
      {},
      { stylingConfig, evolutionConfig: { numEvolutions: 20 } },
    );
    const goldens = await synthesizer.generateGoldensFromScratch({
      numGoldens: 2,
    });
    expect(goldens).toHaveLength(2);
    for (const { additionalMetadata } of goldens)
      expect(additionalMetadata?.evolutions).not.toContain(
        Evolution.MULTICONTEXT,
      );

    const onlyMulticontext = setUp(
      {},
      {
        stylingConfig,
        evolutionConfig: { evolutions: { [Evolution.MULTICONTEXT]: 1 } },
      },
    ).synthesizer;
    await expect(
      onlyMulticontext.generateGoldensFromScratch({ numGoldens: 1 }),
    ).rejects.toThrow("none that can be used here");
  });

  it("copies the style of existing goldens, without keeping it", async () => {
    const { model, synthesizer } = setUp();
    const goldens = await synthesizer.generateGoldensFromGoldens({
      goldens: [new Golden({ input: "How do I pay?" })],
    });
    expect(goldens).toHaveLength(2);
    expect(model.prompts[0]).toContain("How do I pay?");
    await expect(
      synthesizer.generateGoldensFromScratch({ numGoldens: 1 }),
    ).rejects.toThrow("must be set");
  });

  it("uses the contexts of existing goldens that have one", async () => {
    const { synthesizer } = setUp({}, { stylingConfig });
    const goldens = await synthesizer.generateGoldensFromGoldens({
      goldens: [
        new Golden({ input: "a", context: ["one"], sourceFile: "a.md" }),
        new Golden({ input: "b" }),
      ],
      maxGoldensPerGolden: 1,
    });
    expect(goldens).toHaveLength(1);
    expect(goldens[0]).toMatchObject({ context: ["one"], sourceFile: "a.md" });
  });
});

describe("generating from documents", () => {
  const contextConstructionConfig = {
    chunkSize: 8,
    embedder: new FakeEmbeddings(),
  };
  const paragraphs = (word: string) =>
    Array.from({ length: 12 }, (_, i) => `${word} number ${i} is here.`).join(
      "\n",
    );

  it("groups the chunks of each document", async () => {
    const { model, synthesizer } = setUp();
    const file = write("a.md", paragraphs("Refund"));
    const goldens = await synthesizer.generateGoldensFromDocs({
      documentPaths: [file],
      contextConstructionConfig,
    });
    expect(goldens).toHaveLength(6);
    for (const golden of goldens) {
      expect(golden.context).toHaveLength(3);
      expect(new Set(golden.context).size).toBe(3);
      expect(golden.sourceFile).toBe(file);
      expect(golden.additionalMetadata?.context_quality).toBe(0.75);
    }
    // Scoring the chunks is part of the cost.
    expect(synthesizer.synthesisCost).toBe(model.prompts.length * 0.5);
  });

  it("goes on without a document it can't use, if another works", async () => {
    const { synthesizer } = setUp();
    const small = write("small.txt", "Hi");
    const config = { ...contextConstructionConfig, minContextLength: 2 };
    const goldens = await synthesizer.generateGoldensFromDocs({
      documentPaths: [small, write("a.txt", paragraphs("Refund"))],
      contextConstructionConfig: config,
    });
    expect(goldens).toHaveLength(6);
    await expect(
      synthesizer.generateGoldensFromDocs({
        documentPaths: [small],
        contextConstructionConfig: config,
      }),
    ).rejects.toThrow("less than the minimum context size of 2");
  });

  it("tells the model which document each chunk is from, across them", async () => {
    const { model, synthesizer } = setUp();
    const goldens = await synthesizer.generateGoldensFromDocs({
      documentPaths: [
        write("a.txt", paragraphs("Refund")),
        write("b.txt", paragraphs("Return")),
      ],
      contextConstructionConfig: {
        ...contextConstructionConfig,
        allowCrossFileContexts: true,
        targetFilesPerContext: 2,
      },
    });
    for (const { additionalMetadata } of goldens)
      expect(additionalMetadata?.context_source_files).toHaveLength(2);
    expect(model.prompts.join()).toContain("[SOURCE: ");
    // It's only for the model.
    expect(goldens[0].context?.join()).not.toContain("[SOURCE: ");
  });

  it("reads text in the encoding it's in", async () => {
    const latin = write("latin.txt", Buffer.from("café", "latin1"));
    expect(await readDocument(latin)).toEqual(["café"]);
    expect(await readDocument(write("utf8.md", "café"))).toEqual(["café"]);
    expect(await readDocument(latin, "utf-8")).toEqual(["café"]);
    expect(await readDocument(latin, "latin-1")).toEqual(["café"]);
    expect(await readDocument(write("crlf.md", "a\r\nb"))).toEqual(["a\nb"]);
    await expect(readDocument(write("a.csv", ""))).rejects.toThrow(
      "Unsupported file format: .csv",
    );
  });

  it("splits by tokens, with an overlap", async () => {
    const tokenizer = await loadTokenizer();
    const text = "one two three four five";
    expect(splitIntoChunks([text], tokenizer, 2, 0)).toEqual([
      "one two",
      " three four",
      " five",
    ]);
    expect(splitIntoChunks([text], tokenizer, 3, 1)).toEqual([
      "one two three",
      " three four five",
    ]);
    expect(splitIntoChunks(["one", "two"], tokenizer, 9, 0)).toEqual([
      "one",
      "two",
    ]);
  });
});

describe("merging contexts across documents", () => {
  const context = (file: string, chunk: string): SourcedContext => ({
    chunks: [chunk],
    sourceFiles: file ? [file] : [],
    chunkSourceFiles: file ? [file] : [],
  });
  const vectors: Record<string, number[]> = {
    a1: [1, 0],
    a2: [1, 0],
    b1: [0, 1],
    c1: [1, 0.1],
  };
  const embedder = () => new FakeEmbeddings((text) => vectors[text] ?? [0, 0]);

  it("uses each context once, with the most similar of another", async () => {
    const { contexts } = await mergeAcrossFiles(
      [
        context("a", "a1"),
        context("a", "a2"),
        context("b", "b1"),
        context("c", "c1"),
      ],
      embedder(),
      { targetFilesPerContext: 2, maxFilesPerContext: 3 },
    );
    expect(contexts.map(({ chunks }) => chunks)).toEqual([
      ["a1", "c1"],
      ["a2", "b1"],
    ]);
    expect(labelChunks(contexts[0])).toEqual([
      "[SOURCE: a] a1",
      "[SOURCE: c] c1",
    ]);
  });

  it("embeds nothing when there's only one document", async () => {
    const model = embedder();
    const contexts = [context("a", "a1"), context("a", "a2")];
    const merged = await mergeAcrossFiles(contexts, model, {
      maxFilesPerContext: 3,
    });
    expect(merged.contexts).toBe(contexts);
    expect(model.calls).toBe(0);
  });

  it("needs at least two documents to merge", async () => {
    await expect(
      mergeAcrossFiles([], embedder(), {
        targetFilesPerContext: 1,
        maxFilesPerContext: 3,
      }),
    ).rejects.toThrow("`targetFilesPerContext` must be at least 2");
  });
});

describe("saving goldens", () => {
  it.each(["json", "csv", "jsonl"] as const)(
    "writes the last ones to a %s file a dataset can load",
    async (fileType) => {
      const { synthesizer } = setUp();
      await synthesizer.generateGoldensFromContexts({ contexts: [["one"]] });
      const goldens =
        await synthesizer.generateConversationalGoldensFromContexts({
          contexts: [["one", "two"]],
        });
      const filePath = await synthesizer.saveAs({
        fileType,
        directory: path.join(directory, "new"),
        fileName: "goldens",
      });
      expect(path.basename(filePath)).toBe(`goldens.${fileType}`);

      const dataset = new EvaluationDataset();
      const load = {
        json: "addGoldensFromJSON",
        csv: "addGoldensFromCSV",
        jsonl: "addGoldensFromJSONL",
      } as const;
      await dataset[load[fileType]]({ filePath });
      expect(dataset.goldens).toHaveLength(2);
      expect(dataset.goldens[0]).toMatchObject({
        scenario: goldens[0].scenario,
        expectedOutcome: goldens[0].expectedOutcome,
        context: ["one", "two"],
      });
    },
  );

  it("says what's wrong before writing anything", async () => {
    const { synthesizer } = setUp();
    const save = (options: object) =>
      synthesizer.saveAs({ fileType: "json", directory, ...options });
    await expect(save({})).rejects.toThrow("No synthetic goldens found");
    await expect(save({ fileType: "xml" })).rejects.toThrow(
      "Available file types to save as: csv, json, jsonl",
    );
    await expect(save({ fileName: "a.json" })).rejects.toThrow("periods");
    expect(fs.readdirSync(directory)).toEqual([]);
  });
});

describe("generating goldens into a dataset", () => {
  it("adds them to the ones it has", async () => {
    const { synthesizer } = setUp();
    const dataset = new EvaluationDataset({
      goldens: [new Golden({ input: "mine" })],
    });
    const added = await dataset.generateGoldensFromContexts({
      contexts: [["one"]],
      synthesizer,
    });
    expect(added).toHaveLength(2);
    expect(dataset.goldens.slice(1)).toEqual(added);
  });

  it("generates nothing a multi-turn dataset couldn't hold", async () => {
    const { model, synthesizer } = setUp();
    const dataset = new EvaluationDataset({
      goldens: [new ConversationalGolden({ scenario: "S" })],
    });
    await expect(
      dataset.generateGoldensFromContexts({ contexts: [["one"]], synthesizer }),
    ).rejects.toThrow("multi-turn dataset");
    expect(model.prompts).toHaveLength(0);
  });
});

describe("deepeval generate", () => {
  const generate = (...args: string[]) =>
    buildProgram().parseAsync(["node", "deepeval", "generate", ...args]);

  it.each([
    ["docs", "`--documents` is required"],
    ["contexts", "`--contexts-file` is required"],
    ["goldens", "`--goldens-file` is required"],
    ["scratch", "`--num-goldens` is required"],
  ])("says what --method %s needs", async (method, message) => {
    await expect(
      generate("--method", method, "--variation", "single-turn"),
    ).rejects.toThrow(message);
  });

  it("saves the goldens it generates", async () => {
    const fromContexts = jest
      .spyOn(Synthesizer.prototype, "generateGoldensFromContexts")
      .mockResolvedValue([]);
    const saveAs = jest
      .spyOn(Synthesizer.prototype, "saveAs")
      .mockResolvedValue("saved.csv");
    const before = process.env.OPENAI_API_KEY;
    process.env.OPENAI_API_KEY = "sk-test";
    try {
      await generate(
        ...["--method", "contexts", "--variation", "single-turn"],
        ...["--contexts-file", write("contexts.json", '[["one"]]')],
        ...["--no-include-expected", "--file-type", "CSV"],
        ...["--output-dir", directory],
      );
    } finally {
      if (before === undefined) delete process.env.OPENAI_API_KEY;
      else process.env.OPENAI_API_KEY = before;
    }
    expect(fromContexts).toHaveBeenCalledWith(
      expect.objectContaining({
        contexts: [["one"]],
        includeExpectedOutput: false,
        maxGoldensPerContext: 2,
      }),
    );
    expect(saveAs).toHaveBeenCalledWith(
      expect.objectContaining({ fileType: "csv", directory }),
    );
  });
});
