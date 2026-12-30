import * as fs from "node:fs";
import * as path from "node:path";
import { getLogger } from "@/logger";
import { importOptional } from "@/models/utils";

const logger = getLogger("deepeval.synthesizer");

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
      decode(await fs.promises.readFile(file), file, encoding).replace(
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
  "utf-16-le": "utf-16le",
  "utf-16-be": "utf-16be",
  cp932: "shift_jis",
  cp936: "gbk",
  cp949: "euc-kr",
  "mac-roman": "macintosh",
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
function decode(contents: Buffer, file: string, encoding?: string): string {
  if (contents[0] === 0xff && contents[1] === 0xfe)
    return new TextDecoder("utf-16le").decode(contents);
  if (contents[0] === 0xfe && contents[1] === 0xff)
    return new TextDecoder("utf-16be").decode(contents);
  const text =
    (encoding ? decodeAs(encoding, contents) : undefined) ??
    decodeAs("utf-8", contents);
  if (text !== undefined) return text;
  // Any bytes at all are valid in it, so nothing says that it's right.
  logger.warning(
    `${file} isn't ${encoding ? `${encoding} or ` : ""}UTF-8, so it's read as windows-1252. If its text comes out wrong, set the \`encoding\` it's in.`,
  );
  return new TextDecoder("windows-1252").decode(contents);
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

/** A character is at most four bytes, and so at most four tokens. */
const MAX_TOKENS_INSIDE_CHARACTER = 3;

/** The nearest place to cut before `end` that isn't inside a character. */
function wholeCharacters(
  tokens: number[],
  tokenizer: Tokenizer,
  start: number,
  end: number,
): number {
  if (end >= tokens.length) return tokens.length;
  const earliest = Math.max(start + 1, end - MAX_TOKENS_INSIDE_CHARACTER);
  for (let cut = end; cut >= earliest; cut--)
    if (!tokenizer.decode(tokens.slice(start, cut)).endsWith("\uFFFD"))
      return cut;
  return end;
}

/** Chunks of up to `size` tokens. Each section starts a new one. */
export function splitIntoChunks(
  sections: string[],
  tokenizer: Tokenizer,
  size: number,
  overlap: number,
): string[] {
  const chunks: string[] = [];
  for (const section of sections) {
    const tokens = tokenizer.encode(section);
    let start = 0;
    while (start < tokens.length) {
      const end = wholeCharacters(tokens, tokenizer, start, start + size);
      const chunk = tokenizer.decode(tokens.slice(start, end));
      if (chunk) chunks.push(chunk);
      if (end >= tokens.length) break;
      const next = Math.max(start + 1, end - overlap);
      start =
        overlap > 0 ? wholeCharacters(tokens, tokenizer, start, next) : next;
    }
  }
  return chunks;
}
