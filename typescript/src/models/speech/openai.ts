import { readSetting } from "@/config/settings";
import {
  DeepEvalBaseSTT,
  DeepEvalBaseTTS,
  type SynthesisResult,
  type TranscriptionResult,
} from "@/models/speech/base";
import { requireApiKey } from "@/models/utils";
import { Audio } from "@/test-case/audio";
import { readPcm, secondsOf } from "@/voice/pcm";

/** USD per million characters. */
const TTS_PRICES: Record<string, number> = {
  "tts-1": 15,
  "tts-1-hd": 30,
};
/** USD per minute of speech, by OpenAI's own estimate. It's billed by token. */
const TTS_MINUTE_PRICES: Record<string, number> = { "gpt-4o-mini-tts": 0.015 };
/** USD per million tokens, in and out. */
const STT_TOKEN_PRICES: Record<string, [number, number]> = {
  "gpt-4o-transcribe": [6, 10],
  "gpt-4o-mini-transcribe": [3, 5],
};
/** USD per minute. */
const STT_MINUTE_PRICES: Record<string, number> = { "whisper-1": 0.006 };

const PER_MILLION = 1_000_000;

export interface OpenAISpeechOptions {
  model?: string;
  /** Defaults to `OPENAI_API_KEY`. */
  apiKey?: string;
  baseURL?: string;
}

/** Made on first use, but with the key checked right away. */
function openAIClient({ apiKey, baseURL }: OpenAISpeechOptions) {
  const key = requireApiKey(
    apiKey ?? readSetting("OPENAI_API_KEY"),
    "OpenAI",
    "OPENAI_API_KEY",
  );
  const create = async () => {
    const { default: OpenAI } = await import("openai");
    return new OpenAI({ apiKey: key, baseURL });
  };
  let client: ReturnType<typeof create> | undefined;
  return () => (client ??= create());
}

export interface OpenAITTSModelOptions extends OpenAISpeechOptions {
  /** Defaults to `alloy`. */
  voice?: string;
  /** How to speak, for models that can be told. */
  instructions?: string;
}

export class OpenAITTSModel extends DeepEvalBaseTTS {
  private readonly model: string;
  private readonly getClient: ReturnType<typeof openAIClient>;

  constructor(private readonly options: OpenAITTSModelOptions = {}) {
    super();
    this.model = options.model ?? "gpt-4o-mini-tts";
    this.getClient = openAIClient(options);
  }

  async synthesize(
    text: string,
    { voice }: { voice?: string } = {},
  ): Promise<SynthesisResult> {
    const client = await this.getClient();
    const response = await client.audio.speech.create({
      model: this.model,
      voice: voice ?? this.options.voice ?? "alloy",
      input: text,
      response_format: "wav",
      ...(this.options.instructions && {
        instructions: this.options.instructions,
      }),
    });
    const audio = Audio.fromBytes(
      new Uint8Array(await response.arrayBuffer()),
      {
        mimeType: "audio/wav",
        encoding: "wav",
        sampleRate: this.sampleRate,
      },
    );
    return { audio, cost: await this.costOf(text, audio) };
  }

  private async costOf(text: string, audio: Audio): Promise<number | null> {
    const price = TTS_PRICES[this.model];
    if (price !== undefined) return (text.length / PER_MILLION) * price;
    const minutePrice = TTS_MINUTE_PRICES[this.model];
    if (minutePrice === undefined) return null;
    return (secondsOf(await readPcm(audio)) / 60) * minutePrice;
  }

  getModelName(): string {
    return this.model;
  }
}

export interface OpenAISTTModelOptions extends OpenAISpeechOptions {
  /** An ISO code such as `en`. Detected when left out. */
  language?: string;
}

export class OpenAISTTModel extends DeepEvalBaseSTT {
  private readonly model: string;
  private readonly getClient: ReturnType<typeof openAIClient>;

  constructor(private readonly options: OpenAISTTModelOptions = {}) {
    super();
    this.model = options.model ?? "gpt-4o-transcribe";
    this.getClient = openAIClient(options);
  }

  async transcribe(
    audio: Audio,
    { language = this.options.language }: { language?: string } = {},
  ): Promise<TranscriptionResult> {
    const client = await this.getClient();
    const { toFile } = await import("openai");
    const response = await client.audio.transcriptions.create({
      model: this.model,
      file: await toFile(
        await audio.getBytes(),
        audio.filename || "audio.wav",
        { type: audio.mimeType },
      ),
      ...(language && language !== "auto" && { language }),
    });
    return { text: response.text, cost: this.costOf(audio, response.usage) };
  }

  private costOf(audio: Audio, usage: unknown): number | null {
    const { type, input_tokens, output_tokens, seconds } = (usage ?? {}) as {
      type?: string;
      input_tokens?: number;
      output_tokens?: number;
      seconds?: number;
    };
    const tokenPrices = STT_TOKEN_PRICES[this.model];
    if (type === "tokens" && tokenPrices)
      return (
        ((input_tokens ?? 0) * tokenPrices[0] +
          (output_tokens ?? 0) * tokenPrices[1]) /
        PER_MILLION
      );
    const minutePrice = STT_MINUTE_PRICES[this.model];
    const duration = seconds ?? audio.duration;
    return minutePrice !== undefined && duration !== undefined
      ? (duration / 60) * minutePrice
      : null;
  }

  getModelName(): string {
    return this.model;
  }
}
