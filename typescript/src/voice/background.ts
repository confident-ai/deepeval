import * as fs from "node:fs/promises";
import type { BackgroundNoise } from "@/dataset/persona";
import { getLogger } from "@/logger";
import { decodeWav, resample, type Pcm } from "@/voice/pcm";

const logger = getLogger("deepeval.voice.background");

const DOWNLOAD_TIMEOUT_MS = 30_000;
const MAX_CACHED = 8;
const loaded = new Map<string, Promise<Pcm>>();

/** Read once, and used for every turn. */
function load(audio: string): Promise<Pcm> {
  let pcm = loaded.get(audio);
  if (!pcm) {
    if (loaded.size >= MAX_CACHED)
      loaded.delete(loaded.keys().next().value as string);
    pcm = read(audio).then(decodeWav);
    // So that it's tried again next time.
    pcm.catch(() => loaded.delete(audio));
    loaded.set(audio, pcm);
  }
  return pcm;
}

async function read(audio: string): Promise<Buffer> {
  if (!/^https?:\/\//i.test(audio)) return fs.readFile(audio);
  const response = await fetch(audio, {
    signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
  });
  if (!response.ok) throw new Error(`Downloading it gave ${response.status}.`);
  return Buffer.from(await response.arrayBuffer());
}

/** Loops the noise underneath what the caller says. */
export async function withBackground(
  speech: Pcm,
  noise: BackgroundNoise | undefined,
): Promise<Pcm> {
  if (!noise?.volume || speech.samples.length === 0) return speech;
  let bed: Int16Array;
  try {
    bed = resample(await load(noise.audio), speech.sampleRate);
  } catch (error) {
    // The call is only less realistic without it.
    logger.warning(
      `Leaving out the background noise '${noise.audio.split("?")[0]}', which has to be a 16-bit WAV file or a link to one: ${(error as Error).message}`,
    );
    return speech;
  }
  if (bed.length === 0) return speech;
  const { volume } = noise;
  const samples = speech.samples.map((sample, i) =>
    Math.max(
      -32768,
      Math.min(32767, sample + Math.trunc(bed[i % bed.length] * volume)),
    ),
  );
  return { samples, sampleRate: speech.sampleRate };
}
