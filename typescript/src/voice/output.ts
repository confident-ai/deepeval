import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { getSettings } from "@/config/settings";
import { isReadOnlyFileSystem } from "@/config/utils";
import { getLogger } from "@/logger";
import type { ConversationalTestCase, Turn } from "@/test-case";
import { renderCall } from "@/voice/timeline";

const logger = getLogger("deepeval.voice.output");

/** Outside the cache folder, as clearing a cache shouldn't delete recordings. */
const DEFAULT_FOLDER = ".deepeval-voice-simulations";

const EXTENSIONS: Record<string, string> = {
  "audio/mpeg": "mp3",
  "audio/opus": "opus",
  "audio/aac": "aac",
  "audio/flac": "flac",
  "audio/pcm": "pcm",
};

/** Where to write recordings, or `null` to write none. */
export function resolveOutputDir(outputDir?: string | null): string | null {
  if (isReadOnlyFileSystem()) return null;
  if (outputDir !== undefined) return outputDir;
  const folder = getSettings().DEEPEVAL_VOICE_FOLDER || DEFAULT_FOLDER;
  // A shell expands this, but a `.env` file doesn't.
  return folder.replace(/^~(?=$|[\\/])/, os.homedir());
}

/** `simulation-2026-08-10_12-30-00` */
export function runLabel(date = new Date()): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  const day = [date.getFullYear(), date.getMonth() + 1, date.getDate()];
  const time = [date.getHours(), date.getMinutes(), date.getSeconds()];
  return `simulation-${day.map(pad).join("-")}_${time.map(pad).join("-")}`;
}

/** Makes a folder of its own for a run, even if others start the same second. */
export function createRunFolder(outputDir: string): string {
  const folder = path.join(outputDir, runLabel());
  try {
    fs.mkdirSync(outputDir, { recursive: true });
    for (let n = 1; ; n++) {
      const unique = n === 1 ? folder : `${folder}_${n}`;
      try {
        fs.mkdirSync(unique);
        return unique;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
      }
    }
  } catch {
    // Saving to it fails as well, which is where that's reported.
    return folder;
  }
}

/**
 * Write a file for each turn and, with `callTurns`, one for the whole of the
 * call they're from. A failure is only logged: the simulation itself has succeeded.
 */
export async function saveConversationAudio(
  testCase: ConversationalTestCase,
  folder: string,
  callTurns?: Turn[],
): Promise<void> {
  try {
    fs.mkdirSync(folder, { recursive: true });
    const write = (name: string, bytes: Buffer) =>
      fs.writeFileSync(path.join(folder, `deepeval-${name}`), bytes);

    let userTurns = 0;
    const written = new Set<string>();
    for (const { role, audio } of testCase.turns) {
      if (role === "user") userTurns++;
      if (!audio) continue;
      const extension = EXTENSIONS[audio.mimeType] ?? "wav";
      const base = `turn-${userTurns}-${role}`;
      let name = `${base}.${extension}`;
      // The agent can have more than one turn between two of the user's.
      for (let n = 2; written.has(name); n++)
        name = `${base}-${n}.${extension}`;
      written.add(name);
      write(name, await audio.getBytes());
    }
    if (callTurns) {
      const conversation = await renderCall(callTurns, "mono");
      if (conversation) write("conversation.wav", conversation);
    }
    if (testCase.audio)
      write("call-recording.wav", await testCase.audio.getBytes());
  } catch (error) {
    logger.warning(`Couldn't save the audio of a simulation: ${error}`);
  }
}

/** A folder name that stays inside its parent. */
export function safeFolderName(name: string): string {
  const safe = name.replace(/[^\p{L}\p{N} ._-]+/gu, "_").trim();
  return /^\.*$/.test(safe) ? "_" : safe.slice(0, 100);
}
