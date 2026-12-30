// 16-bit PCM and WAV, the format every voice connector exchanges.

import { Audio } from "@/test-case/audio";

/** Mono samples. */
export interface Pcm {
  samples: Int16Array;
  sampleRate: number;
}

export const FRAME_MS = 20;
export const DEFAULT_SILENCE_RMS = 300;

const WAV_HEADER_BYTES = 44;
const PCM_FORMAT = 1;
const EXTENSIBLE_FORMAT = 0xfffe;

/** Copied, since a `Buffer` often isn't aligned the way samples have to be. */
export function bytesToSamples(bytes: Uint8Array): Int16Array {
  const samples = new Int16Array(Math.floor(bytes.length / 2));
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < samples.length; i++)
    samples[i] = view.getInt16(i * 2, true);
  return samples;
}

export function samplesToBytes(samples: Int16Array): Buffer {
  const bytes = Buffer.allocUnsafe(samples.length * 2);
  for (let i = 0; i < samples.length; i++)
    bytes.writeInt16LE(samples[i], i * 2);
  return bytes;
}

/** Read a 16-bit WAV, mixing its channels into one. */
export function decodeWav(wav: Buffer): Pcm {
  if (
    wav.length < 12 ||
    wav.toString("latin1", 0, 4) !== "RIFF" ||
    wav.toString("latin1", 8, 12) !== "WAVE"
  )
    throw new Error("Expected WAV audio.");

  let format: { channels: number; sampleRate: number } | undefined;
  let offset = 12;
  while (offset + 8 <= wav.length) {
    const id = wav.toString("latin1", offset, offset + 4);
    const start = offset + 8;
    // A streamed WAV is written before its length is known, so the length it
    // gives can be far past the end.
    const end = Math.min(start + wav.readUInt32LE(offset + 4), wav.length);
    if (id === "fmt ") {
      if (end - start < 16) break;
      const encoding = wav.readUInt16LE(start);
      const bits = wav.readUInt16LE(start + 14);
      if (![PCM_FORMAT, EXTENSIBLE_FORMAT].includes(encoding) || bits !== 16)
        throw new Error(
          `Expected 16-bit PCM WAV, got ${bits}-bit with format ${encoding}.`,
        );
      format = {
        channels: wav.readUInt16LE(start + 2),
        sampleRate: wav.readUInt32LE(start + 4),
      };
    } else if (id === "data") {
      if (!format?.sampleRate || !format.channels) break;
      return {
        samples: downmix(
          bytesToSamples(wav.subarray(start, end)),
          format.channels,
        ),
        sampleRate: format.sampleRate,
      };
    }
    // Chunks are padded to an even length.
    offset = end + ((end - start) % 2);
  }
  throw new Error("The WAV audio has no format or no data.");
}

/** `samples` has the channels of each moment next to each other. */
export function encodeWav(
  samples: Int16Array,
  sampleRate: number,
  channels = 1,
): Buffer {
  const data = samplesToBytes(samples);
  const header = Buffer.alloc(WAV_HEADER_BYTES);
  header.write("RIFF", 0, "latin1");
  header.writeUInt32LE(36 + data.length, 4);
  header.write("WAVEfmt ", 8, "latin1");
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(PCM_FORMAT, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * channels * 2, 28);
  header.writeUInt16LE(channels * 2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36, "latin1");
  header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

/** Mix the channels of each moment, which are next to each other, into one. */
export function downmix(samples: Int16Array, channels: number): Int16Array {
  if (channels === 1) return samples;
  const mono = new Int16Array(Math.floor(samples.length / channels));
  for (let i = 0; i < mono.length; i++) {
    let sum = 0;
    for (let channel = 0; channel < channels; channel++)
      sum += samples[i * channels + channel];
    mono[i] = Math.trunc(sum / channels);
  }
  return mono;
}

export function resample(
  { samples, sampleRate }: Pcm,
  toRate: number,
): Int16Array {
  if (sampleRate === toRate || samples.length === 0) return samples;
  const resampled = new Int16Array(
    Math.max(1, Math.round((samples.length * toRate) / sampleRate)),
  );
  const step = sampleRate / toRate;
  for (let i = 0; i < resampled.length; i++) {
    const position = i * step;
    const left = Math.min(Math.floor(position), samples.length - 1);
    const right = Math.min(left + 1, samples.length - 1);
    const difference = samples[right] - samples[left];
    resampled[i] = Math.trunc(samples[left] + difference * (position - left));
  }
  return resampled;
}

export function rms(samples: Int16Array): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  return Math.sqrt(sum / samples.length);
}

/** Split into frames of `FRAME_MS`, the last one filled up with silence. */
export function* framesOf({ samples, sampleRate }: Pcm): Generator<Int16Array> {
  const size = Math.max(1, Math.floor((sampleRate * FRAME_MS) / 1000));
  for (let offset = 0; offset < samples.length; offset += size) {
    const frame = samples.slice(offset, offset + size);
    if (frame.length === size) {
      yield frame;
    } else {
      const padded = new Int16Array(size);
      padded.set(frame);
      yield padded;
    }
  }
}

/** Whether any moment of it is louder than `threshold`. */
export function hasSound(pcm: Pcm, threshold = DEFAULT_SILENCE_RMS): boolean {
  for (const frame of framesOf(pcm)) if (rms(frame) >= threshold) return true;
  return false;
}

export const secondsOf = ({ samples, sampleRate }: Pcm) =>
  samples.length / sampleRate;

export function concatSamples(parts: Int16Array[]): Int16Array {
  const joined = new Int16Array(
    parts.reduce((length, part) => length + part.length, 0),
  );
  let offset = 0;
  for (const part of parts) {
    joined.set(part, offset);
    offset += part.length;
  }
  return joined;
}

export const silence = (seconds: number, sampleRate: number): Pcm => ({
  samples: new Int16Array(Math.round(seconds * sampleRate)),
  sampleRate,
});

export async function readPcm(audio: Audio): Promise<Pcm> {
  try {
    return decodeWav(await audio.getBytes());
  } catch (error) {
    throw new Error(
      `Voice simulations need 16-bit WAV audio, and this is ${audio.mimeType}: ${(error as Error).message}`,
    );
  }
}

export function toAudio(pcm: Pcm, startTime?: number): Audio {
  return Audio.fromBytes(encodeWav(pcm.samples, pcm.sampleRate), {
    mimeType: "audio/wav",
    sampleRate: pcm.sampleRate,
    encoding: "wav",
    duration: secondsOf(pcm),
    startTime,
  });
}
