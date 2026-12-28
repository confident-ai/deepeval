import type { DeepEvalBaseSTT, DeepEvalBaseTTS } from "@/models/speech";
import { Audio } from "@/test-case/audio";
import {
  BaseVoiceConnector,
  type ConnectorTurn,
} from "@/voice/connectors/base";
import { readPcm, secondsOf } from "@/voice/pcm";
import { now, sleep } from "@/voice/turn";

/** Takes what the caller said, and returns the agent's reply. */
export type VoiceAgentCallback = (
  audio: Audio,
) => Audio | ConnectorTurn | Promise<Audio | ConnectorTurn>;

/** Calls an agent in this process, with no network in between. */
export class CallbackVoiceConnector extends BaseVoiceConnector {
  constructor(
    private readonly agent: VoiceAgentCallback,
    options: { sampleRate?: number } = {},
  ) {
    super();
    if (typeof agent !== "function")
      throw new TypeError("'agent' must be a function.");
    this.sampleRate = options.sampleRate ?? this.sampleRate;
  }

  /** Put a voice on an agent that reads and writes text. */
  static fromTextAgent(
    agent: (text: string) => string | Promise<string>,
    options: { tts: DeepEvalBaseTTS; stt: DeepEvalBaseSTT; voice?: string },
  ): CallbackVoiceConnector {
    const { tts, stt, voice } = options;
    return new CallbackVoiceConnector(
      async (heard) => {
        const { text } = await stt.transcribe(heard);
        const reply = await agent(text);
        const { audio } = await tts.synthesize(reply, { voice });
        return { audio, transcript: reply, providerTranscript: text };
      },
      { sampleRate: tts.sampleRate },
    );
  }

  async connect(): Promise<void> {}
  async disconnect(): Promise<void> {}

  async exchangeTurn(audio: Audio): Promise<ConnectorTurn> {
    const inputStartedAt = now();
    // Both sides take the time they'd take to say, as on a call.
    await sleep(secondsOf(await readPcm(audio)));
    const inputEndedAt = now();
    const result = await this.agent(audio);
    const turn = result instanceof Audio ? { audio: result } : result;
    if (!turn || (!turn.audio && turn.transcript === undefined))
      throw new TypeError(
        "Your voice agent must return an Audio, or an object with its 'audio'.",
      );
    const audioStartedAt = now();
    if (turn.audio) await sleep(secondsOf(await readPcm(turn.audio)));
    return {
      ...turn,
      latencyMs: turn.latencyMs ?? (audioStartedAt - inputEndedAt) * 1000,
      inputStartedAt: turn.inputStartedAt ?? inputStartedAt,
      audioStartedAt: turn.audioStartedAt ?? audioStartedAt,
    };
  }
}
