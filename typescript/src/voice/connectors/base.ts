import type { Audio } from "@/test-case/audio";
import {
  Playback,
  type SentAudio,
  type SpeakingOptions,
  type VoiceLine,
} from "@/voice/line";
import {
  DEFAULT_SILENCE_RMS,
  readPcm,
  secondsOf,
  toAudio,
  type Pcm,
} from "@/voice/pcm";
import {
  AgentEventQueue,
  countCutOff,
  listen,
  now,
  replyEvents,
  sleep,
  turnDetectionTiming,
  type AgentEvent,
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

  /** @internal For a caller who interrupts. `undefined` when it can't be done. */
  openLine(): VoiceLine | undefined {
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
  protected abstract sendPcm(
    pcm: Pcm,
    options?: SpeakingOptions,
  ): Promise<SentAudio>;

  /** Whether the agent says when it's done, so that silence is only a pause. */
  protected get signalsTurnComplete(): boolean {
    return false;
  }

  protected isHeld(): boolean {
    return false;
  }

  /** Seconds the agent spent waiting on us, which aren't its own latency. */
  protected heldTimeBetween(_start: number, _end: number): number {
    return 0;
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
    // A click or a breath isn't the agent saying something. Nor is text alone,
    // unless it was waited for: it's the transcript of what was already heard.
    const isSpeech =
      seconds >= MIN_SPEECH_S || (startTimeoutS > 0 && speech.transcript);
    return isSpeech ? speech : undefined;
  }

  /** @internal */
  override openLine(): VoiceLine {
    return {
      playback: new Playback(this.events, this.receiveSampleRate),
      sampleRate: this.receiveSampleRate,
      silenceThresholdRms: this.silenceThresholdRms,
      endOfTurnSilenceMs: this.endOfTurnSilenceMs,
      maxTurnTimeoutS: this.maxTurnTimeoutS,
      signalsTurnComplete: () => this.signalsTurnComplete,
      isHeld: () => this.isHeld(),
      heldTimeBetween: (start, end) => this.heldTimeBetween(start, end),
      say: async (pcm) => {
        const { sent, cutOff } = await this.say(pcm);
        if (cutOff.length === 0) return sent;
        const events = new AgentEventQueue();
        cutOff.forEach((event) => events.push(event));
        return { ...sent, cutOff: await this.hearOut(events, 0, 0) };
      },
      interrupt: (pcm, isStopped) =>
        this.sendPcm(pcm, { isStopped, isInterruption: true }),
    };
  }

  /**
   * Take the caller's turn, and leave the agent's reply to it in `events`.
   * `cutOff` is what the agent said and gave up on in the meantime.
   */
  private async say(
    input: Pcm,
  ): Promise<{ sent: SentAudio; cutOff: AgentEvent[] }> {
    this.events.drain();
    const sent = await this.sendPcm(input);
    const { speechEndedAt } = sent;
    const received = this.events.drain();
    const cutOff = received.splice(
      0,
      countCutOff(received, speechEndedAt, {
        sampleRate: this.receiveSampleRate,
        silenceThresholdRms: this.silenceThresholdRms,
        endOfTurnSilenceMs: this.silenceThatEndsTurn,
      }),
    );
    this.pushAll(cutOff.filter(({ providerTranscript }) => providerTranscript));
    this.pushAll(
      replyEvents(received, speechEndedAt, this.silenceThresholdRms),
    );
    return { sent, cutOff };
  }

  private pushAll(events: AgentEvent[]): void {
    events.forEach((event) => this.events.push(event));
  }

  async exchangeTurn(audio: Audio): Promise<ConnectorTurn> {
    const input = await readPcm(audio);
    if (this.callEnded) return {};
    const { sent, cutOff } = await this.say(input);
    const { startedAt, speechEndedAt } = sent;
    let speech = await this.listen(this.maxTurnTimeoutS);
    if (!speech.pcm && !speech.transcript && cutOff.length > 0) {
      // It had already said all it was going to.
      const { providerTranscript } = speech;
      this.pushAll(
        cutOff.map((event) => ({ ...event, providerTranscript: undefined })),
      );
      speech = { ...(await this.listen(0)), providerTranscript };
    }
    const latencyS =
      speech.startedAt === undefined
        ? undefined
        : speech.startedAt -
          speechEndedAt -
          this.heldTimeBetween(speechEndedAt, speech.startedAt);
    return {
      audio: speech.pcm && toAudio(speech.pcm),
      transcript: speech.transcript,
      providerTranscript: speech.providerTranscript,
      latencyMs:
        latencyS === undefined ? undefined : Math.max(0, latencyS) * 1000,
      inputStartedAt: startedAt,
      audioStartedAt: speech.startedAt,
    };
  }

  private get silenceThatEndsTurn(): number | undefined {
    return this.signalsTurnComplete ? undefined : this.endOfTurnSilenceMs;
  }

  private hearOut(
    events: AgentEventQueue,
    startTimeoutS: number,
    maxTurnTimeoutS: number,
  ): Promise<AgentSpeech> {
    return listen(events, {
      sampleRate: this.receiveSampleRate,
      silenceThresholdRms: this.silenceThresholdRms,
      endOfTurnSilenceMs: this.silenceThatEndsTurn,
      startTimeoutS,
      maxTurnTimeoutS,
      transcriptGraceS: this.transcriptGraceS,
      isHeld: () => this.isHeld(),
    });
  }

  private async listen(startTimeoutS: number): Promise<AgentSpeech> {
    // Nothing more is coming, though some may not have been read yet.
    const speech = await (this.callEnded
      ? this.hearOut(this.events, 0, 0)
      : this.hearOut(this.events, startTimeoutS, this.maxTurnTimeoutS));
    if (speech.pcm && speech.startedAt !== undefined && !this.callEnded) {
      // Audio can arrive faster than it plays. A caller hears it out.
      const heardAt = speech.startedAt + secondsOf(speech.pcm);
      if (heardAt > now()) await sleep(heardAt - now());
    }
    return speech;
  }
}
