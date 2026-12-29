import type { DeepEvalBaseSTT, DeepEvalBaseTTS } from "@/models/speech";
import { Audio } from "@/test-case/audio";
import {
  BaseVoiceConnector,
  type ConnectorTurn,
} from "@/voice/connectors/base";
import { Playback, type SentAudio, type VoiceLine } from "@/voice/line";
import {
  FRAME_MS,
  framesOf,
  readPcm,
  resample,
  secondsOf,
  toAudio,
  type Pcm,
} from "@/voice/pcm";
import {
  AgentEventQueue,
  now,
  RealTimePacer,
  sleep,
  turnDetectionTiming,
  type TurnDetection,
} from "@/voice/turn";

/** Takes what the caller said, and returns the agent's reply. */
export type VoiceAgentCallback = (
  audio: Audio,
) => Audio | ConnectorTurn | Promise<Audio | ConnectorTurn>;

export interface CallbackConnectorOptions {
  sampleRate?: number;
  /**
   * How long the agent gets to think and speak, for a caller who interrupts.
   * Defaults to `balanced`.
   */
  turnDetection?: TurnDetection;
}

/** Calls an agent in this process, with no network in between. */
export class CallbackVoiceConnector extends BaseVoiceConnector {
  private readonly timing: ReturnType<typeof turnDetectionTiming>;

  constructor(
    private readonly agent: VoiceAgentCallback,
    options: CallbackConnectorOptions = {},
  ) {
    super();
    if (typeof agent !== "function")
      throw new TypeError("'agent' must be a function.");
    this.sampleRate = options.sampleRate ?? this.sampleRate;
    this.timing = turnDetectionTiming(options.turnDetection);
  }

  /** Put a voice on an agent that reads and writes text. */
  static fromTextAgent(
    agent: (text: string) => string | Promise<string>,
    options: {
      tts: DeepEvalBaseTTS;
      stt: DeepEvalBaseSTT;
      voice?: string;
      turnDetection?: TurnDetection;
    },
  ): CallbackVoiceConnector {
    const { tts, stt, voice, turnDetection } = options;
    return new CallbackVoiceConnector(
      async (heard) => {
        const { text } = await stt.transcribe(heard);
        const reply = await agent(text);
        const { audio } = await tts.synthesize(reply, { voice });
        return { audio, transcript: reply, providerTranscript: text };
      },
      { sampleRate: tts.sampleRate, turnDetection },
    );
  }

  private async ask(audio: Audio): Promise<ConnectorTurn> {
    const result = await this.agent(audio);
    const turn = result instanceof Audio ? { audio: result } : result;
    if (!turn || (!turn.audio && turn.transcript === undefined))
      throw new TypeError(
        "Your voice agent must return an Audio, or an object with its 'audio'.",
      );
    return turn;
  }

  /**
   * @internal A function can't hear the caller while it's answering. It's made to
   * go quiet when it's interrupted, as an agent that listens would.
   */
  override openLine(): VoiceLine {
    const { sampleRate } = this;
    const queue = new AgentEventQueue();
    const playback = new Playback(queue, sampleRate);
    let asked = 0;

    const reply = async (pcm: Pcm) => {
      const question = ++asked;
      try {
        const { audio, transcript, providerTranscript } = await this.ask(
          toAudio(pcm),
        );
        const spoken = audio && (await readPcm(audio));
        // The caller has said something else since.
        if (question !== asked) return;
        const receivedAt = now();
        queue.push({ receivedAt, transcript, providerTranscript });
        if (spoken)
          queue.push({ receivedAt, audio: resample(spoken, sampleRate) });
        queue.push({ receivedAt, turnComplete: true });
      } catch (error) {
        if (question !== asked) return;
        queue.push({ receivedAt: now(), error: error as Error });
      }
    };
    const speak = async (
      pcm: Pcm,
      isStopped: () => boolean = () => false,
    ): Promise<SentAudio> => {
      const startedAt = now();
      const pacer = new RealTimePacer();
      for (const _frame of framesOf(pcm)) {
        await pacer.next();
        if (isStopped()) return { startedAt, speechEndedAt: now() };
      }
      await sleep(FRAME_MS / 1000);
      const speechEndedAt = now();
      void reply(pcm);
      return { startedAt, speechEndedAt };
    };
    return {
      playback,
      sampleRate,
      silenceThresholdRms: this.silenceThresholdRms,
      ...this.timing,
      signalsTurnComplete: () => true,
      isHeld: () => false,
      heldTimeBetween: () => 0,
      say: (pcm) => {
        // The caller has moved on from a reply that took too long, so what's
        // left of it doesn't answer what they say now.
        asked++;
        playback.clear();
        return speak(pcm);
      },
      interrupt: (pcm, isStopped) => {
        asked++;
        queue.push({ receivedAt: now(), interrupted: true });
        return speak(pcm, isStopped);
      },
    };
  }

  async connect(): Promise<void> {}
  async disconnect(): Promise<void> {}

  async exchangeTurn(audio: Audio): Promise<ConnectorTurn> {
    const inputStartedAt = now();
    // Both sides take the time they'd take to say, as on a call.
    await sleep(secondsOf(await readPcm(audio)));
    const inputEndedAt = now();
    const turn = await this.ask(audio);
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
