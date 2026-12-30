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
  rms,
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
const SILENCE_CHECK_S = 1;

/** The agent's reply to one thing the caller said. */
export interface ConnectorTurn {
  audio?: Audio;
  /** What the agent said. Without one, `audio` is transcribed. */
  transcript?: string;
  /** What the agent heard the caller say. */
  providerTranscript?: string;
  /** When the caller stopped, on the same clock. Early, if the call ended. */
  inputEndedAt?: number;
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
  /** How long the caller waits for the agent to begin, if they'd hang up. */
  patienceS?: number;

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

  /** Why the call ended, when it isn't because the agent hung up. */
  get endReason(): string | undefined {
    return undefined;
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
  /**
   * Hang up once neither side has said anything for this long, such as on a line
   * that went dead. Off by default.
   */
  silenceTimeoutS?: number;
}

/** A connector whose agent can be heard at any time. */
export abstract class StreamingConnector extends BaseVoiceConnector {
  protected readonly connectTimeoutS: number;
  protected endOfTurnSilenceMs: number;
  protected maxTurnTimeoutS: number;
  protected transcriptGraceS = 0;
  protected events = new AgentEventQueue();
  private ended = false;
  private lostBecause?: string;
  private readonly silenceTimeoutS?: number;
  private silenceTimer?: NodeJS.Timeout;
  private isCallerSpeaking = false;
  /** When either side was last heard, or will be, for audio that came early. */
  private soundUntil = 0;

  constructor(options: StreamingConnectorOptions = {}) {
    super();
    const timing = turnDetectionTiming(options.turnDetection);
    this.endOfTurnSilenceMs = timing.endOfTurnSilenceMs;
    this.maxTurnTimeoutS = timing.maxTurnTimeoutS;
    this.connectTimeoutS = options.connectTimeoutS ?? 15;
    this.silenceTimeoutS = options.silenceTimeoutS;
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

  override get endReason(): string | undefined {
    return this.lostBecause;
  }

  override get canListen(): boolean {
    return true;
  }

  protected resetCall(): void {
    this.events = new AgentEventQueue();
    this.ended = false;
    this.lostBecause = undefined;
  }

  /** Pass on what came from the agent. */
  protected receiveEvent(event: Omit<AgentEvent, "receivedAt">): void {
    const receivedAt = now();
    const { audio } = event;
    if (this.silenceTimer && audio && rms(audio) >= this.silenceThresholdRms)
      this.soundUntil =
        Math.max(this.soundUntil, receivedAt) +
        audio.length / this.receiveSampleRate;
    this.events.push({ ...event, receivedAt });
  }

  /** For once the call is set up. {@link stopWatchingSilence} has to follow. */
  protected watchSilence(): void {
    this.stopWatchingSilence();
    const { silenceTimeoutS } = this;
    if (!silenceTimeoutS) return;
    this.soundUntil = now();
    this.silenceTimer = setInterval(
      () => {
        if (this.isCallerSpeaking || this.isHeld()) this.soundUntil = now();
        if (now() - this.soundUntil < silenceTimeoutS) return;
        this.endCall(`Nobody said anything for ${silenceTimeoutS}s`);
        this.disconnect().catch(() => {});
      },
      Math.min(SILENCE_CHECK_S, silenceTimeoutS / 4) * 1000,
    );
  }

  protected stopWatchingSilence(): void {
    clearInterval(this.silenceTimer);
    this.silenceTimer = undefined;
  }

  private async sendSpeech(
    pcm: Pcm,
    options?: SpeakingOptions,
  ): Promise<SentAudio> {
    this.isCallerSpeaking = true;
    try {
      return await this.sendPcm(pcm, options);
    } finally {
      this.isCallerSpeaking = false;
      this.soundUntil = Math.max(this.soundUntil, now());
    }
  }

  /** `reason` is for when the agent didn't hang up. */
  protected endCall(reason?: string): void {
    if (this.ended) return;
    this.ended = true;
    this.lostBecause = reason;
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
      interrupt: (pcm, isStopped) => this.sendSpeech(pcm, { isStopped }),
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
    const sent = await this.sendSpeech(input);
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
    if (this.callEnded) return { inputStartedAt: now(), inputEndedAt: now() };
    const { sent, cutOff } = await this.say(input);
    const { startedAt, speechEndedAt } = sent;
    let speech = await this.listen(
      Math.min(this.maxTurnTimeoutS, this.patienceS ?? Infinity),
    );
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
      inputEndedAt: speechEndedAt,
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
