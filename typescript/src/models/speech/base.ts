import type { Audio } from "@/test-case/audio";

export interface SynthesisResult {
  /** 16-bit WAV. */
  audio: Audio;
  /** In USD. `null` when it isn't known. */
  cost: number | null;
}

/** Turns the simulated user's messages into speech. */
export abstract class DeepEvalBaseTTS {
  /** Of the audio it makes, in Hz. */
  sampleRate = 24000;

  /** `voice` is the persona's, and falls back to the model's own. */
  abstract synthesize(
    text: string,
    options?: { voice?: string },
  ): Promise<SynthesisResult>;

  abstract getModelName(): string;
}

export interface TranscriptionResult {
  text: string;
  /** In USD. `null` when it isn't known. */
  cost: number | null;
}

/** Turns a voice agent's replies into text. */
export abstract class DeepEvalBaseSTT {
  /** With `language: "auto"`, detect it, whatever the model is set up with. */
  abstract transcribe(
    audio: Audio,
    options?: { language?: string },
  ): Promise<TranscriptionResult>;

  abstract getModelName(): string;
}
