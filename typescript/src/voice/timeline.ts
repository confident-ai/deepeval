import type { Turn } from "@/test-case";
import { encodeWav, readPcm, resample, type Pcm } from "@/voice/pcm";

interface Clip {
  role: Turn["role"];
  startTime: number;
  pcm: Pcm;
}

/** Each turn's audio, and when in the call it was. */
async function clipsOf(turns: Turn[]): Promise<Clip[]> {
  const clips: Clip[] = [];
  let previousEnd = 0;
  for (const { role, audio } of turns) {
    if (!audio) continue;
    const pcm = await readPcm(audio);
    // A clip with no time goes after the one before it.
    const startTime = audio.startTime ?? previousEnd;
    clips.push({ role, startTime, pcm });
    previousEnd = Math.max(
      previousEnd,
      startTime + pcm.samples.length / pcm.sampleRate,
    );
  }
  return clips;
}

/**
 * Lay the turns' audio out as it was heard, keeping pauses and overlaps.
 *
 * - `mono` starts at the first clip, as the time before it is the simulator's.
 * - `stereo` starts when the call connected, with the caller on the left and the
 *   agent on the right.
 */
export async function renderCall(
  turns: Turn[],
  layout: "mono" | "stereo",
): Promise<Buffer | undefined> {
  const clips = await clipsOf(turns);
  if (clips.length === 0) return undefined;
  const channels = layout === "stereo" ? 2 : 1;
  const { sampleRate } = clips[0].pcm;
  const origin =
    layout === "stereo" ? 0 : Math.min(...clips.map((c) => c.startTime));

  const placed = clips.map(({ role, startTime, pcm }) => ({
    channel: layout === "stereo" && role === "assistant" ? 1 : 0,
    offset: Math.round((startTime - origin) * sampleRate),
    samples: resample(pcm, sampleRate),
  }));
  const length = placed.reduce(
    (max, { offset, samples }) => Math.max(max, offset + samples.length),
    0,
  );
  const mixed = new Int16Array(length * channels);
  for (const { channel, offset, samples } of placed) {
    for (let i = 0; i < samples.length; i++) {
      const at = (offset + i) * channels + channel;
      // Two voices at once can be louder than a sample can hold.
      mixed[at] = Math.max(-32768, Math.min(32767, mixed[at] + samples[i]));
    }
  }
  return encodeWav(mixed, sampleRate, channels);
}
