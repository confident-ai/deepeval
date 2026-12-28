import * as fs from "node:fs";
import * as path from "node:path";
import Papa from "papaparse";
import { fileTimestamp } from "@/dataset/dataset";
import { ConversationalGolden, type Golden } from "@/dataset/golden";
import { joinContext } from "@/dataset/utils";

const FILE_TYPES = ["csv", "json", "jsonl"] as const;

export interface SaveGoldensOptions {
  fileType: (typeof FILE_TYPES)[number];
  directory: string;
  /** Without an extension. Defaults to the time. */
  fileName?: string;
  /** Don't print where they were saved. */
  quiet?: boolean;
}

/** The same columns as Python's `save_as`, with nothing left out. */
function toRecord(golden: Golden | ConversationalGolden) {
  if (golden instanceof ConversationalGolden)
    return {
      scenario: golden.scenario,
      expected_outcome: golden.expectedOutcome ?? null,
      context: golden.context ?? null,
      source_files: golden.additionalMetadata?.source_files ?? null,
    };
  return {
    input: golden.input,
    actual_output: golden.actualOutput ?? null,
    expected_output: golden.expectedOutput ?? null,
    context: golden.context ?? null,
    source_file: golden.sourceFile ?? null,
  };
}

/** Returns the path written. */
export async function saveGoldens(
  goldens: (Golden | ConversationalGolden)[],
  { fileType, directory, fileName, quiet = false }: SaveGoldensOptions,
): Promise<string> {
  const type = FILE_TYPES.find((one) => one === fileType?.toLowerCase());
  if (!type)
    throw new Error(
      `Invalid file type. Available file types to save as: ${FILE_TYPES.join(", ")}`,
    );
  if (fileName?.includes("."))
    throw new Error(
      "`fileName` should not contain periods or file extensions. The file extension will be added based on `fileType`.",
    );
  if (goldens.length === 0)
    throw new Error(
      "No synthetic goldens found. Please generate goldens before saving goldens.",
    );

  const records = goldens.map(toRecord);
  const contents = {
    json: () => JSON.stringify(records, null, 4),
    jsonl: () =>
      records.map((record) => `${JSON.stringify(record)}\n`).join(""),
    csv: () =>
      Papa.unparse(
        records.map((record) => ({
          ...record,
          context: joinContext(record.context ?? undefined),
        })),
      ),
  }[type]();

  await fs.promises.mkdir(directory, { recursive: true });
  const file = path.join(directory, `${fileName || fileTimestamp()}.${type}`);
  await fs.promises.writeFile(file, contents, "utf-8");
  if (!quiet) console.log(`Synthetic goldens saved at ${file}!`);
  return file;
}
