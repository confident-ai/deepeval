import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import { importOptional } from "@/models/utils";
import {
  StreamingConnector,
  type StreamingConnectorOptions,
} from "@/voice/connectors/base";
import {
  assertSignalingUrl,
  createSignaling,
  type Signaling,
} from "@/voice/connectors/webrtc-signaling";
import type * as WebRTC from "@/voice/connectors/webrtc-types";
import { assertHeaders, parseObject } from "@/voice/connectors/websocket";
import type { SentAudio, SpeakingOptions } from "@/voice/line";
import {
  bytesToSamples,
  FRAME_MS,
  framesOf,
  resample,
  samplesToBytes,
  type Pcm,
} from "@/voice/pcm";
import { now } from "@/voice/turn";

const logger = getLogger("deepeval.voice.webrtc");

/** What WebRTC carries audio at. */
const SAMPLE_RATE = 48000;
const FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) / 1000;
/** Replaced by the one that's agreed on. */
const OPUS_PAYLOAD_TYPE = 111;
const DEFAULT_ICE_SERVERS = ["stun:stun.l.google.com:19302"];
/** Not every agent has text, so not having it can't hold up the call. */
const CHANNEL_TIMEOUT_S = 2;
/** With no audio for this long after its text closed, the agent is gone. */
const GONE_AFTER_S = 1;
/** Further behind than this, the microphone skips ahead instead of rushing. */
const MAX_LAG_FRAMES = 10;
const TEXT_KEYS = ["transcript", "text", "content", "message"];

export interface WebRTCConnectorOptions extends StreamingConnectorOptions {
  /**
   * Where your agent sets up calls: `http(s)://` to post an SDP offer to, or
   * `ws(s)://` to exchange messages with.
   */
  signalingUrl: string;
  /** Sent when setting up a call, such as for an API key. */
  headers?: Record<string, string>;
  /**
   * The data channel to open. What the agent sends on it is taken as what it
   * said. Defaults to `text`, and `null` opens none.
   */
  dataChannel?: string | null;
  /** The STUN or TURN servers to use. Defaults to Google's STUN server. */
  iceServers?: string[];
  /** How long to wait for what the agent said, after its audio. Defaults to 0. */
  transcriptGraceS?: number;
}

/** An agent that takes WebRTC calls directly. */
export class WebRTCConnector extends StreamingConnector {
  protected readonly receiveSampleRate = SAMPLE_RATE;
  private readonly options: WebRTCConnectorOptions;
  private call?: Call;

  constructor(options: WebRTCConnectorOptions) {
    super(options);
    assertSignalingUrl(options.signalingUrl);
    assertHeaders(options.headers, "WebRTCConnector");
    this.options = options;
    this.transcriptGraceS = options.transcriptGraceS ?? 0;
  }

  async connect(): Promise<void> {
    await this.disconnect();
    this.resetCall();
    const werift: WebRTC.Werift = await importOptional(
      "werift",
      "WebRTCConnector",
    );
    const opus = await importOptional("opusscript", "WebRTCConnector");
    const call: Call = new Call(werift, opus.default ?? opus, this.options, {
      onAudio: (audio) => this.receiveEvent({ audio }),
      onText: (transcript) => this.receiveEvent({ transcript }),
      onCallEnd: (reason) => {
        if (this.call !== call || this.callEnded) return;
        if (reason) logger.warning(`${reason}.`);
        this.endCall(reason);
      },
    });
    this.call = call;
    let timer: NodeJS.Timeout | undefined;
    const timeout = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(
        () =>
          reject(
            new DeepEvalError(
              `${call.missing} within ${this.connectTimeoutS}s of calling ${this.options.signalingUrl}.`,
            ),
          ),
        this.connectTimeoutS * 1000,
      );
    });
    try {
      await Promise.race([call.open(), timeout]);
    } catch (error) {
      await this.disconnect();
      throw error;
    } finally {
      clearTimeout(timer);
    }
    this.watchSilence();
  }

  /** Send the agent text on the data channel. */
  sendText(text: string): void {
    if (!this.call?.sendText(text))
      throw new DeepEvalError(
        "WebRTCConnector has no open data channel to send text on.",
      );
  }

  protected async sendPcm(
    pcm: Pcm,
    { isStopped }: SpeakingOptions = {},
  ): Promise<SentAudio> {
    if (!this.call) throw new DeepEvalError("WebRTCConnector isn't connected.");
    const startedAt = now();
    await this.call.microphone.speak(
      { samples: resample(pcm, SAMPLE_RATE), sampleRate: SAMPLE_RATE },
      () => this.callEnded || (isStopped?.() ?? false),
    );
    return { startedAt, speechEndedAt: now() };
  }

  async disconnect(): Promise<void> {
    this.stopWatchingSilence();
    const { call } = this;
    this.call = undefined;
    await call?.close();
  }
}

interface CallHandlers {
  onAudio(audio: Int16Array): void;
  onText(text: string): void;
  /** `reason` is for when nobody hung up. */
  onCallEnd(reason?: string): void;
}

/** One call: the connection, the caller's microphone, and the agent's voice. */
class Call {
  readonly microphone: Microphone;
  /** What the call is still waiting for. */
  missing = "The agent didn't answer";

  private readonly peer: WebRTC.PeerConnection;
  private readonly decoder: WebRTC.OpusCodec;
  private readonly signaling: Signaling;
  private channel?: WebRTC.DataChannel;
  private agentTrack?: WebRTC.Track;
  private lastSequence?: number;
  private lastPacketAt = 0;
  private goneTimer?: NodeJS.Timeout;
  private isClosed = false;

  private readonly connected = signal();
  private readonly trackArrived = signal();
  private readonly channelOpen = signal();

  constructor(
    werift: WebRTC.Werift,
    Opus: WebRTC.Opus,
    private readonly options: WebRTCConnectorOptions,
    private readonly handlers: CallHandlers,
  ) {
    this.peer = new werift.RTCPeerConnection({
      iceServers: (options.iceServers ?? DEFAULT_ICE_SERVERS).map((urls) => ({
        urls,
      })),
      codecs: { audio: [werift.useOPUS()], video: [] },
    });
    this.decoder = new Opus(SAMPLE_RATE, 1);
    this.microphone = new Microphone(werift, new Opus(SAMPLE_RATE, 1));
    this.signaling = createSignaling(options.signalingUrl, options.headers);
  }

  async open(): Promise<void> {
    const { peer, signaling } = this;
    peer.addTransceiver(this.microphone.track, { direction: "sendrecv" });
    peer.ontrack = ({ track }) => this.attachTrack(track);
    peer.ondatachannel = ({ channel }) => this.attachChannel(channel);
    peer.connectionStateChange.subscribe((state) => this.onState(state));
    const { dataChannel = "text" } = this.options;
    if (dataChannel) this.attachChannel(peer.createDataChannel(dataChannel));

    await peer.setLocalDescription(await peer.createOffer());
    if (this.isClosed) return;
    const answer = await signaling.exchange(peer.localDescription!.sdp);
    if (this.isClosed) return;
    this.missing = "The connection to the agent wasn't made";
    await peer.setRemoteDescription({ type: "answer", sdp: answer });
    signaling.onCandidate((candidate) => {
      peer
        .addIceCandidate(candidate)
        .catch((error) => logger.debug(`Skipped an address: ${error}`));
    });
    await this.connected.promise;
    this.microphone.turnOn();
    this.missing = "No audio came from the agent";
    await this.trackArrived.promise;
    if (this.channel && !(await this.channelOpen.within(CHANNEL_TIMEOUT_S)))
      logger.debug(`The data channel '${dataChannel}' didn't open.`);
  }

  sendText(text: string): boolean {
    if (this.channel?.readyState !== "open") return false;
    this.channel.send(text);
    return true;
  }

  async close(): Promise<void> {
    if (this.isClosed) return;
    this.isClosed = true;
    clearTimeout(this.goneTimer);
    this.microphone.turnOff();
    this.signaling.close();
    try {
      await this.peer.close();
    } catch (error) {
      logger.debug(`Couldn't close the connection cleanly: ${error}`);
    }
    this.decoder.delete();
  }

  private onState(state: string): void {
    if (this.isClosed) return;
    if (state === "connected") this.connected.set();
    if (state === "disconnected") this.checkGone();
    if (state === "closed") this.handlers.onCallEnd();
    if (state === "failed")
      this.handlers.onCallEnd("The connection to the agent was lost");
  }

  private attachTrack(track: WebRTC.Track): void {
    if (this.agentTrack || track.kind !== "audio") return;
    this.agentTrack = track;
    track.onReceiveRtp.subscribe(({ header, payload }) => {
      if (this.isClosed || payload.length === 0) return;
      this.lastPacketAt = now();
      // One that comes after a later one is too late to be heard.
      const ahead =
        this.lastSequence === undefined
          ? 1
          : (header.sequenceNumber - this.lastSequence) & 0xffff;
      if (ahead === 0 || ahead > 0x7fff) return;
      this.lastSequence = header.sequenceNumber;
      try {
        this.handlers.onAudio(bytesToSamples(this.decoder.decode(payload)));
      } catch (error) {
        logger.debug(`Couldn't read a packet of audio: ${error}`);
      }
    });
    this.trackArrived.set();
  }

  private attachChannel(channel: WebRTC.DataChannel): void {
    this.channel ??= channel;
    channel.onmessage = ({ data }) => {
      const text = readText(data);
      if (text && !this.isClosed) this.handlers.onText(text);
    };
    channel.onopen = () => this.channelOpen.set();
    if (channel.readyState === "open") this.channelOpen.set();
    // The first sign of an agent that hung up. The connection only notices
    // after a while.
    channel.onclose = () => this.checkGone();
  }

  /** The agent hung up, unless it's still sending audio. */
  private checkGone(): void {
    if (this.isClosed || this.goneTimer || !this.connected.isSet) return;
    this.goneTimer = setTimeout(() => {
      this.goneTimer = undefined;
      const isGone = now() - this.lastPacketAt >= GONE_AFTER_S * 0.9;
      if (isGone && !this.isClosed) this.handlers.onCallEnd();
    }, GONE_AFTER_S * 1000);
  }
}

/** Sends the caller's audio, and silence whenever there is none, in real time. */
class Microphone {
  readonly track: WebRTC.Track;
  private timer?: NodeJS.Timeout;
  private startedAt = 0;
  private sent = 0;
  private speech?: {
    frames: Int16Array[];
    isOver: () => boolean;
    done: () => void;
  };

  constructor(
    private readonly werift: WebRTC.Werift,
    private readonly encoder: WebRTC.OpusCodec,
  ) {
    this.track = new werift.MediaStreamTrack({ kind: "audio" });
  }

  turnOn(): void {
    this.startedAt = now();
    this.timer = setInterval(() => this.sendDue(), FRAME_MS / 2);
  }

  turnOff(): void {
    clearInterval(this.timer);
    this.timer = undefined;
    this.endSpeech();
    this.encoder.delete();
  }

  /** Over once all of `pcm` is sent, or `isOver`. */
  speak(pcm: Pcm, isOver: () => boolean): Promise<void> {
    this.endSpeech();
    const frames = [...framesOf(pcm)];
    if (!this.timer || frames.length === 0) return Promise.resolve();
    return new Promise((done) => (this.speech = { frames, isOver, done }));
  }

  private endSpeech(): void {
    this.speech?.done();
    this.speech = undefined;
  }

  private sendDue(): void {
    const due = Math.floor(((now() - this.startedAt) * 1000) / FRAME_MS);
    if (due - this.sent > MAX_LAG_FRAMES) {
      this.startedAt += ((due - this.sent - 1) * FRAME_MS) / 1000;
      this.sendFrame();
      return;
    }
    while (this.sent < due) this.sendFrame();
  }

  private sendFrame(): void {
    if (this.speech?.isOver()) this.endSpeech();
    // Speech is over once its last frame has had its time, not when it's sent.
    if (this.speech?.frames.length === 0) this.endSpeech();
    const frame = this.speech?.frames.shift() ?? new Int16Array(FRAME_SAMPLES);
    const { RtpHeader, RtpPacket } = this.werift;
    const header = new RtpHeader({
      sequenceNumber: this.sent & 0xffff,
      timestamp: (this.sent * FRAME_SAMPLES) >>> 0,
      payloadType: OPUS_PAYLOAD_TYPE,
      marker: this.sent === 0,
    });
    const packet = this.encoder.encode(samplesToBytes(frame), FRAME_SAMPLES);
    // Copied, as the encoder's memory is its own to reuse.
    this.track.writeRtp(new RtpPacket(header, Buffer.from(packet)));
    this.sent++;
  }
}

/** Text as it is, or from the usual places in JSON. */
export function readText(data: string | Buffer): string | undefined {
  const text = data.toString().trim();
  if (!/^[{[]/.test(text)) return text || undefined;
  try {
    JSON.parse(text);
  } catch {
    return text;
  }
  const message = parseObject(text);
  const found = TEXT_KEYS.map((key) => message?.[key]).find(
    (value) => typeof value === "string" && value.trim(),
  );
  return found?.trim();
}

/** Something to wait for that happens once. */
function signal() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => (resolve = done));
  const state = {
    promise,
    isSet: false,
    set() {
      state.isSet = true;
      resolve();
    },
    async within(seconds: number): Promise<boolean> {
      let timer: NodeJS.Timeout | undefined;
      const timeout = new Promise<void>((done) => {
        timer = setTimeout(done, seconds * 1000);
      });
      await Promise.race([promise, timeout]);
      clearTimeout(timer);
      return state.isSet;
    },
  };
  return state;
}
