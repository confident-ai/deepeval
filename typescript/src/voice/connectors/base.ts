import type { Audio } from "@/test-case/audio";
import {
  DEFAULT_SILENCE_RMS,
  readPcm,
  secondsOf,
  toAudio,
  type Pcm,
} from "@/voice/pcm";
import {
  AgentEventQueue,
  listen,
  now,
  replyEvents,
  sleep,
  turnDetectionTiming,
  type AgentSpeech,
  type TurnDetection,
} from "@/voice/turn";

const MIN_SPEECH_S = 0.3;

/** The agent's reply to one thing the caller said. */
export interface ConnectorTurn {
  audio?: Audio;
  /** What the agent said. Without one, `audio` is transcribed. */
  transcript?: string;
  /** What the agent heard the caller say. */
  providerTranscript?: string;
  /** From the caller finishing to the agent starting. */
  latencyMs?: number;
  /** When the caller's audio began going out, from `performance.now()`, in seconds. */
  inputStartedAt?: number;
  /** When the agent began talking, on the same clock. */
  audioStartedAt?: number;
}

/**
 * How a simulation reaches a voice agent. Extend this for a transport none of
 * the built-in connectors speak.
 */
export abstract class BaseVoiceConnector {
  /** Of the audio passed to {@link exchangeTurn}. */
  sampleRate = 24000;
  silenceThresholdRms = DEFAULT_SILENCE_RMS;

  /** Open the call. Everything that belongs to one call is set up here. */
  abstract connect(): Promise<void>;
  /** Say `audio` to the agent, and return its whole reply. */
  abstract exchangeTurn(audio: Audio): Promise<ConnectorTurn>;
  /** Has to be safe to call more than once, and after a failed `connect()`. */
  abstract disconnect(): Promise<void>;

  /** Whether the agent has hung up. */
  get callEnded(): boolean {
    return false;
  }

  /** False when the connector is tied to something calls can't share. */
  get supportsParallelCalls(): boolean {
    return true;
  }

  /** Whether {@link hear} works, so that nothing has to be said to listen. */
  get canListen(): boolean {
    return false;
  }

  /**
   * Hear the agent without saying anything, waiting up to `startTimeoutS` for it
   * to begin. With `0`, only what it has already begun to say.
   */
  async hear(_startTimeoutS: number): Promise<AgentSpeech | undefined> {
    return undefined;
  }

  /**
   * The connector for another call. A shallow copy, which works as long as
   * `connect()` replaces everything that belongs to one call.
   */
  clone(): this {
    return Object.assign(Object.create(Object.getPrototypeOf(this)), this);
  }
}

export interface StreamingConnectorOptions {
  /** How long the agent has to be quiet to have finished. */
  turnDetection?: TurnDetection;
  /** Anything quieter is taken as silence. */
  silenceThresholdRms?: number;
  /** How long to wait for a connection. Defaults to 15. */
  connectTimeoutS?: number;
}

export interface SentAudio {
  startedAt: number;
  /** When the caller stopped speaking, which any silence sent after isn't. */
  speechEndedAt: number;
}

/** A connector whose agent can be heard at any time. */
export abstract class StreamingConnector extends BaseVoiceConnector {
  protected readonly connectTimeoutS: number;
  protected endOfTurnSilenceMs: number;
  protected maxTurnTimeoutS: number;
  protected transcriptGraceS = 0;
  protected events = new AgentEventQueue();
  private ended = false;

  constructor(options: StreamingConnectorOptions = {}) {
    super();
    const timing = turnDetectionTiming(options.turnDetection);
    this.endOfTurnSilenceMs = timing.endOfTurnSilenceMs;
    this.maxTurnTimeoutS = timing.maxTurnTimeoutS;
    this.connectTimeoutS = options.connectTimeoutS ?? 15;
    this.silenceThresholdRms =
      options.silenceThresholdRms ?? this.silenceThresholdRms;
  }

  /** Of the audio events. */
  protected abstract get receiveSampleRate(): number;
  /** Send `pcm` at the speed it's spoken, stopping early if the call ends. */
  protected abstract sendPcm(pcm: Pcm): Promise<SentAudio>;

  /** Whether the agent says when it's done, so that silence is only a pause. */
  protected get signalsTurnComplete(): boolean {
    return false;
  }

  protected isHeld(): boolean {
    return false;
  }

  override get callEnded(): boolean {
    return this.ended;
  }

  override get canListen(): boolean {
    return true;
  }

  protected resetCall(): void {
    this.events = new AgentEventQueue();
    this.ended = false;
  }

  protected endCall(): void {
    if (this.ended) return;
    this.ended = true;
    this.events.push({ receivedAt: now(), callEnded: true });
  }

  override async hear(startTimeoutS: number): Promise<AgentSpeech | undefined> {
    const speech = await this.listen(startTimeoutS);
    const seconds = speech.pcm ? secondsOf(speech.pcm) : 0;
    // A click or a breath isn't the agent saying something.
    return seconds >= MIN_SPEECH_S || speech.transcript ? speech : undefined;
  }

  async exchangeTurn(audio: Audio): Promise<ConnectorTurn> {
    const input = await readPcm(audio);
    if (this.callEnded) return {};
    this.events.drain();
    const { startedAt, speechEndedAt } = await this.sendPcm(input);
    const waiting = replyEvents(
      this.events.drain(),
      speechEndedAt,
      this.silenceThresholdRms,
    );
    waiting.forEach((event) => this.events.push(event));

    const speech = await this.listen(this.maxTurnTimeoutS);
    if (speech.pcm && speech.startedAt !== undefined && !this.callEnded) {
      // Audio can arrive faster than it plays. A caller hears it out.
      const heardAt =
        speech.startedAt + speech.pcm.samples.length / speech.pcm.sampleRate;
      if (heardAt > now()) await sleep(heardAt - now());
    }
    return {
      audio: speech.pcm && toAudio(speech.pcm),
      transcript: speech.transcript,
      providerTranscript: speech.providerTranscript,
      latencyMs:
        speech.startedAt === undefined
          ? undefined
          : Math.max(0, speech.startedAt - speechEndedAt) * 1000,
      inputStartedAt: startedAt,
      audioStartedAt: speech.startedAt,
    };
  }

  private listen(startTimeoutS: number): Promise<AgentSpeech> {
    return listen(this.events, {
      sampleRate: this.receiveSampleRate,
      silenceThresholdRms: this.silenceThresholdRms,
      endOfTurnSilenceMs: this.signalsTurnComplete
        ? undefined
        : this.endOfTurnSilenceMs,
      // Nothing more is coming, though some may not have been read yet.
      startTimeoutS: this.callEnded ? 0 : startTimeoutS,
      maxTurnTimeoutS: this.callEnded ? 0 : this.maxTurnTimeoutS,
      transcriptGraceS: this.transcriptGraceS,
      isHeld: () => this.isHeld(),
    });
  }
}
