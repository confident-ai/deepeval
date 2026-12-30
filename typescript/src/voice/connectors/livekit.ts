import { randomUUID } from "node:crypto";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import { importOptional } from "@/models/utils";
import {
  StreamingConnector,
  type StreamingConnectorOptions,
} from "@/voice/connectors/base";
import type { SentAudio, SpeakingOptions } from "@/voice/line";
import type * as LiveKit from "@/voice/connectors/livekit-types";
import { framesOf, resample, type Pcm } from "@/voice/pcm";
import { now } from "@/voice/turn";

const logger = getLogger("deepeval.voice.livekit");

/** What WebRTC carries audio at. */
const SAMPLE_RATE = 48000;
const TOKEN_TTL_S = 3600;

// What LiveKit's Agents SDK publishes about an agent.
// https://docs.livekit.io/agents/multimodality/text/
const TRANSCRIPTION_TOPIC = "lk.transcription";
const TRANSCRIPTION_FINAL_ATTRIBUTE = "lk.transcription_final";
const TRANSCRIPTION_SEGMENT_ATTRIBUTE = "lk.segment_id";
const AGENT_STATE_ATTRIBUTE = "lk.agent.state";
const BACKGROUND_AUDIO_TRACK = "background_audio";

/** An agent can hang up by closing the room, or by putting the caller out. */
const HUNG_UP_REASONS = [
  "UNKNOWN_REASON",
  "CLIENT_INITIATED",
  "PARTICIPANT_REMOVED",
  "ROOM_DELETED",
  "ROOM_CLOSED",
];

/** An agent goes in and out of `speaking` within one reply. */
const TURN_END_SETTLE_MS = 500;
const TRANSCRIPT_GRACE_S = 1.5;
const TRANSCRIPT_POLL_MS = 50;

export interface LiveKitConnectorOptions extends StreamingConnectorOptions {
  /** Defaults to `LIVEKIT_URL`. */
  url?: string;
  /** Defaults to `LIVEKIT_API_KEY`. */
  apiKey?: string;
  /** Defaults to `LIVEKIT_API_SECRET`. */
  apiSecret?: string;
  /** The agent to dispatch. Without it, one has to join the room by itself. */
  agentName?: string;
  /** Which participant is the agent, when the room has several. */
  agentIdentity?: string;
  /** A room to use, instead of a new one for each call. */
  roomName?: string;
  /** A token of your own to join with, instead of a key and secret. */
  token?: string;
  /** The caller's identity in the room. */
  identity?: string;
}

/**
 * An agent in a LiveKit room.
 *
 * LiveKit keeps the process running once it's been used. A script that should
 * end by itself has to call `dispose()` from `@livekit/rtc-node` when all of its
 * calls are over. Nothing in the process can use LiveKit after that.
 */
export class LiveKitConnector extends StreamingConnector {
  protected readonly receiveSampleRate = SAMPLE_RATE;
  protected readonly options: LiveKitConnectorOptions;
  private readonly identity: string;
  private call?: Call;

  constructor(options: LiveKitConnectorOptions = {}) {
    super(options);
    this.options = {
      ...options,
      url: options.url || process.env.LIVEKIT_URL,
      apiKey: options.apiKey || process.env.LIVEKIT_API_KEY,
      apiSecret: options.apiSecret || process.env.LIVEKIT_API_SECRET,
    };
    this.identity = options.identity ?? "deepeval-test";
    this.transcriptGraceS = TRANSCRIPT_GRACE_S;
    const { url, token, apiKey, apiSecret } = this.options;
    if (!url || !(token || (apiKey && apiSecret)))
      throw new DeepEvalError(
        "LiveKitConnector needs 'url', 'apiKey' and 'apiSecret', or LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET. A 'token' can take the place of the key and secret.",
      );
  }

  override get supportsParallelCalls(): boolean {
    return !this.options.roomName && !this.options.token;
  }

  protected override get signalsTurnComplete(): boolean {
    return this.call?.agentState !== undefined;
  }

  async connect(): Promise<void> {
    await this.disconnect();
    this.resetCall();
    const rtc: LiveKit.Rtc = await importOptional(
      "@livekit/rtc-node",
      "LiveKitConnector",
    );
    const roomName =
      this.options.roomName ?? `deepeval-${randomUUID().slice(0, 13)}`;
    const token = this.options.token ?? (await this.createToken(roomName));
    const call = new Call(rtc, this.options.agentIdentity, {
      onAudio: (audio) => this.receiveEvent({ audio }),
      onSaid: (transcriptSegment) => this.receiveEvent({ transcriptSegment }),
      onHeard: (providerTranscript) =>
        this.receiveEvent({ providerTranscript }),
      onTurnEnd: () => this.receiveEvent({ turnComplete: true }),
      onCallEnd: (reason) => {
        if (this.call !== call || this.callEnded) return;
        const lost =
          reason && `The connection to the LiveKit room was lost (${reason})`;
        if (lost) logger.warning(`${lost}.`);
        this.endCall(lost);
      },
    });
    this.call = call;
    try {
      await call.join(this.options.url as string, token);
      await this.afterJoin(roomName);
      if (!(await call.waitForAgent(this.connectTimeoutS)))
        throw new DeepEvalError(this.describeNoAgent(roomName));
    } catch (error) {
      await this.disconnect();
      throw error;
    }
    this.watchSilence();
  }

  /** For whoever has to bring the other side into the room, such as by phone. */
  protected async afterJoin(_roomName: string): Promise<void> {}

  protected describeNoAgent(roomName: string): string {
    const { agentIdentity } = this.options;
    return `No agent${agentIdentity ? ` '${agentIdentity}'` : ""} joined the LiveKit room '${roomName}' within ${this.connectTimeoutS}s. Check that your agent is running, and that 'agentName' is the name it's registered with.`;
  }

  private async createToken(roomName: string): Promise<string> {
    const { apiKey, apiSecret, agentName } = this.options;
    const server: LiveKit.Server = await importOptional(
      "livekit-server-sdk",
      "LiveKitConnector",
    );
    const token = new server.AccessToken(apiKey, apiSecret, {
      identity: this.identity,
      name: this.identity,
      ttl: TOKEN_TTL_S,
    });
    token.addGrant({
      roomJoin: true,
      room: roomName,
      canPublish: true,
      canSubscribe: true,
      canPublishData: true,
    });
    if (agentName)
      token.roomConfig = new server.RoomConfiguration({
        agents: [new server.RoomAgentDispatch({ agentName })],
      });
    return token.toJwt();
  }

  protected async sendPcm(
    pcm: Pcm,
    { isStopped }: SpeakingOptions = {},
  ): Promise<SentAudio> {
    if (!this.call)
      throw new DeepEvalError("LiveKitConnector isn't connected.");
    const startedAt = now();
    await this.call.speak(
      { samples: resample(pcm, SAMPLE_RATE), sampleRate: SAMPLE_RATE },
      () => this.callEnded || (isStopped?.() ?? false),
    );
    return { startedAt, speechEndedAt: now() };
  }

  async disconnect(): Promise<void> {
    this.stopWatchingSilence();
    const { call } = this;
    this.call = undefined;
    await call?.leave();
  }
}

interface CallHandlers {
  onAudio(audio: Int16Array): void;
  onSaid(text: string): void;
  onHeard(text: string): void;
  onTurnEnd(): void;
  /** `reason` is for when nobody hung up. */
  onCallEnd(reason?: string): void;
}

/** One call: a room, the caller's microphone in it, and the agent's voice. */
class Call {
  /** Set once the agent says what it's doing, which not all of them do. */
  agentState?: string;

  private readonly room: LiveKit.Room;
  private readonly source: LiveKit.AudioSource;
  private microphone?: LiveKit.LocalTrack;
  private agent?: LiveKit.Participant;
  private agentTrack?: LiveKit.Track;
  private audioReader?: ReadableStreamDefaultReader<LiveKit.AudioFrame>;
  private readonly agentHeard: Promise<void>;
  private setAgentHeard!: () => void;
  private readonly ended: Promise<void>;
  private setEnded!: () => void;

  private hasSpoken = false;
  private saidSomething = false;
  private openTranscripts = 0;
  private readonly segmentsRead = new Set<string>();
  private turnEndTimer?: NodeJS.Timeout;

  constructor(
    private readonly rtc: LiveKit.Rtc,
    private readonly agentIdentity: string | undefined,
    private readonly handlers: CallHandlers,
  ) {
    this.room = new rtc.Room();
    this.source = new rtc.AudioSource(SAMPLE_RATE, 1);
    this.agentHeard = new Promise((resolve) => (this.setAgentHeard = resolve));
    this.ended = new Promise((resolve) => (this.setEnded = resolve));
  }

  async join(url: string, token: string): Promise<void> {
    const { room, rtc } = this;
    room.on("trackSubscribed", (track, publication, participant) =>
      this.attach(track, publication, participant),
    );
    // It's published again after a reconnect.
    room.on("trackUnsubscribed", (track) => {
      if (track !== this.agentTrack) return;
      this.agentTrack = undefined;
      this.audioReader?.cancel().catch(() => {});
    });
    room.on("participantDisconnected", ({ identity }) => {
      if (identity === this.agent?.identity) this.end();
    });
    room.on("disconnected", (reason) => {
      const name = rtc.DisconnectReason?.[reason] ?? "UNKNOWN_REASON";
      this.end(HUNG_UP_REASONS.includes(name) ? undefined : name);
    });
    room.on("participantAttributesChanged", (changed, participant) => {
      const state = changed[AGENT_STATE_ATTRIBUTE];
      if (state && this.isAgent(participant)) this.setAgentState(state);
    });
    room.registerTextStreamHandler(TRANSCRIPTION_TOPIC, (reader, sender) => {
      const { identity } = sender;
      // A token of the caller's own decides who they are.
      const isCaller = identity === room.localParticipant?.identity;
      const speaker = room.remoteParticipants.get(identity);
      const isAgent =
        identity === this.agent?.identity ||
        (speaker !== undefined && this.isAgent(speaker));
      if (isCaller || isAgent) void this.readTranscript(reader, isCaller);
    });

    await room.connect(url, token, { autoSubscribe: true, dynacast: false });
    if (!room.localParticipant)
      throw new DeepEvalError("Couldn't join the LiveKit room.");
    this.microphone = rtc.LocalAudioTrack.createAudioTrack(
      "deepeval-user",
      this.source,
    );
    await room.localParticipant.publishTrack(
      this.microphone,
      new rtc.TrackPublishOptions({
        source: rtc.TrackSource.SOURCE_MICROPHONE,
      }),
    );
    // The agent can have been there first.
    for (const participant of room.remoteParticipants.values())
      for (const publication of participant.trackPublications.values())
        if (publication.track)
          this.attach(publication.track, publication, participant);
  }

  async waitForAgent(seconds: number): Promise<boolean> {
    let timer: NodeJS.Timeout | undefined;
    const timeout = new Promise<false>((resolve) => {
      timer = setTimeout(() => resolve(false), seconds * 1000);
    });
    const joined = await Promise.race([
      this.agentHeard.then(() => true),
      this.ended.then(() => false),
      timeout,
    ]);
    clearTimeout(timer);
    return joined;
  }

  async speak(pcm: Pcm, isOver: () => boolean): Promise<void> {
    this.saidSomething = false;
    for (const frame of framesOf(pcm)) {
      if (isOver()) {
        // Up to a second of it is queued.
        this.source.clearQueue?.();
        return;
      }
      // Waits while a second of audio is queued, so this keeps to real time.
      await Promise.race([
        this.source.captureFrame(
          new this.rtc.AudioFrame(frame, SAMPLE_RATE, 1, frame.length),
        ),
        this.ended,
      ]);
    }
    await Promise.race([this.source.waitForPlayout(), this.ended]);
  }

  async leave(): Promise<void> {
    clearTimeout(this.turnEndTimer);
    this.setEnded();
    const steps = [
      () => this.audioReader?.cancel(),
      () => this.room.disconnect(),
      () => this.microphone?.close?.(),
      () => this.source.close(),
    ];
    for (const step of steps) {
      try {
        await step();
      } catch (error) {
        logger.debug(`Couldn't fully leave the room: ${error}`);
      }
    }
  }

  private end(reason?: string): void {
    clearTimeout(this.turnEndTimer);
    this.setEnded();
    this.handlers.onCallEnd(reason);
  }

  /** A room can also have observers, or another agent. */
  private isAgent({ identity, kind }: LiveKit.Participant): boolean {
    return this.agentIdentity !== undefined
      ? identity === this.agentIdentity
      : kind === this.rtc.ParticipantKind.AGENT;
  }

  private attach(
    track: LiveKit.Track,
    publication: LiveKit.TrackPublication,
    participant: LiveKit.Participant,
  ): void {
    if (
      this.agentTrack ||
      (this.agent && this.agent.identity !== participant.identity) ||
      track.kind !== this.rtc.TrackKind.KIND_AUDIO ||
      publication.name === BACKGROUND_AUDIO_TRACK ||
      !this.isAgent(participant)
    )
      return;
    this.agent = participant;
    this.agentTrack = track;
    const state = participant.attributes?.[AGENT_STATE_ATTRIBUTE];
    if (state) this.setAgentState(state);
    this.audioReader = new this.rtc.AudioStream(track, {
      sampleRate: SAMPLE_RATE,
      numChannels: 1,
    }).getReader();
    void this.readAudio(this.audioReader);
    this.setAgentHeard();
  }

  private async readAudio(
    reader: ReadableStreamDefaultReader<LiveKit.AudioFrame>,
  ): Promise<void> {
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) return;
        // Copied, as the frame's memory is LiveKit's to reuse.
        this.handlers.onAudio(new Int16Array(value.data));
      }
    } catch (error) {
      logger.debug(`The agent's audio stopped: ${error}`);
    }
  }

  private async readTranscript(
    reader: LiveKit.TextStreamReader,
    isCaller: boolean,
  ): Promise<void> {
    if (!isCaller) this.openTranscripts++;
    try {
      const text = (await reader.readAll()).trim();
      if (!text) return;
      const { streamId, attributes = {} } = reader.info;
      if (isCaller) {
        // Anything else is revised as the caller goes on.
        if (attributes[TRANSCRIPTION_FINAL_ATTRIBUTE] === "true")
          this.handlers.onHeard(text);
      } else {
        // The agent's is one stream, which is final once it ends. What it says
        // about that comes too late for LiveKit to pass on.
        const segment = attributes[TRANSCRIPTION_SEGMENT_ATTRIBUTE] ?? streamId;
        if (segment !== undefined) {
          if (this.segmentsRead.has(segment)) return;
          this.segmentsRead.add(segment);
        }
        this.saidSomething = true;
        this.handlers.onSaid(text);
      }
    } catch (error) {
      logger.debug(`Couldn't read a transcript: ${error}`);
    } finally {
      if (!isCaller) this.openTranscripts--;
    }
  }

  /** The turn ends when the agent has spoken, and goes back to waiting. */
  private setAgentState(state: string): void {
    this.agentState = state;
    if (state === "speaking" || state === "thinking") {
      clearTimeout(this.turnEndTimer);
      this.turnEndTimer = undefined;
      if (state === "speaking") this.hasSpoken = true;
      return;
    }
    if (!this.hasSpoken || this.turnEndTimer) return;
    const deadline = now() + TURN_END_SETTLE_MS / 1000 + TRANSCRIPT_GRACE_S;
    const endTurn = () => {
      const isTextPending = this.openTranscripts > 0 || !this.saidSomething;
      if (isTextPending && now() < deadline) {
        this.turnEndTimer = setTimeout(endTurn, TRANSCRIPT_POLL_MS);
        return;
      }
      this.turnEndTimer = undefined;
      this.hasSpoken = false;
      this.saidSomething = false;
      this.handlers.onTurnEnd();
    };
    this.turnEndTimer = setTimeout(endTurn, TURN_END_SETTLE_MS);
  }
}
