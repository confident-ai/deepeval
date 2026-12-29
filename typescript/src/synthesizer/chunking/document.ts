import * as fs from "node:fs";
import * as path from "node:path";
import { importOptional } from "@/models/utils";

const FEATURE = "the synthesizer on documents";
const TEXT_EXTENSIONS = [".txt", ".md", ".markdown", ".mdx"];

/** The text of a document, one section for each page of a PDF. */
export async function readDocument(
  file: string,
  encoding?: string,
): Promise<string[]> {
  const extension = path.extname(file).toLowerCase();
  if (TEXT_EXTENSIONS.includes(extension))
    return [
      decode(await fs.promises.readFile(file), encoding).replace(
        /\r\n?/g,
        "\n",
      ),
    ];
  if (extension === ".pdf") {
    const contents = await fs.promises.readFile(file);
    const { extractText } = await importOptional("unpdf", "PDFs");
    const { text } = await extractText(new Uint8Array(contents), {
      mergePages: false,
    });
    return text;
  }
  if (extension === ".docx") {
    const buffer = await fs.promises.readFile(file);
    const mammoth = await importOptional("mammoth", "Word documents");
    const { extractRawText } = mammoth.default ?? mammoth;
    return [(await extractRawText({ buffer })).value];
  }
  throw new Error(`Unsupported file format: ${extension || file}`);
}

/** What Python calls an encoding, where `TextDecoder` has another name. */
const PYTHON_ENCODINGS: Record<string, string> = {
  "latin-1": "latin1",
  "utf-8-sig": "utf-8",
};

/** The text, or `undefined` when it isn't in that encoding. */
function decodeAs(encoding: string, contents: Buffer): string | undefined {
  const name = encoding.toLowerCase().replace(/_/g, "-");
  const decoder = new TextDecoder(PYTHON_ENCODINGS[name] ?? name, {
    fatal: true,
  });
  try {
    return decoder.decode(contents);
  } catch {
    return undefined;
  }
}

/**
 * Works out the encoding when it's not given, or wrong. UTF-16 is only told by
 * its byte order mark, as it can't be ruled out.
 */
function decode(contents: Buffer, encoding?: string): string {
  const asGiven = encoding ? decodeAs(encoding, contents) : undefined;
  if (asGiven !== undefined) return asGiven;
  if (contents[0] === 0xff && contents[1] === 0xfe)
    return new TextDecoder("utf-16le").decode(contents);
  if (contents[0] === 0xfe && contents[1] === 0xff)
    return new TextDecoder("utf-16be").decode(contents);
  return (
    decodeAs("utf-8", contents) ??
    new TextDecoder("windows-1252").decode(contents)
  );
}

export interface Tokenizer {
  encode(text: string): number[];
  decode(tokens: number[]): string;
}

/** The tokenizer Python splits documents with, so chunks come out the same. */
export async function loadTokenizer(): Promise<Tokenizer> {
  const [{ Tiktoken }, ranks] = await Promise.all([
    importOptional("js-tiktoken/lite", FEATURE),
    importOptional("js-tiktoken/ranks/gpt2", FEATURE),
  ]);
  const tokenizer = new Tiktoken(ranks.default?.default ?? ranks.default);
  return {
    // A document can have the text of a special token in it.
    encode: (text) => tokenizer.encode(text, [], []),
    decode: (tokens) => tokenizer.decode(tokens),
  };
}

/** Chunks of `size` tokens. Each section starts a new one. */
export function splitIntoChunks(
  sections: string[],
  tokenizer: Tokenizer,
  size: number,
  overlap: number,
): string[] {
  const chunks: string[] = [];
  for (const section of sections) {
    const tokens = tokenizer.encode(section);
    for (let start = 0; start < tokens.length; start += size - overlap) {
      const chunk = tokenizer.decode(tokens.slice(start, start + size));
      if (chunk) chunks.push(chunk);
      if (start + size >= tokens.length) break;
    }
  }
  return chunks;
}
