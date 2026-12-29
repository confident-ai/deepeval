import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import {
  StreamingConnector,
  type StreamingConnectorOptions,
} from "@/voice/connectors/base";
import type { SentAudio, SpeakingOptions } from "@/voice/line";
import {
  bytesToSamples,
  framesOf,
  resample,
  samplesToBytes,
  silence,
  type Pcm,
} from "@/voice/pcm";
import { now, RealTimePacer, type AgentEvent } from "@/voice/turn";

const logger = getLogger("deepeval.voice.websocket");

export interface BaseWebSocketConnectorOptions
  extends StreamingConnectorOptions {
  /** In Hz. Defaults to 24000. */
  sampleRate?: number;
  /** Silence sent after the caller speaks, so the agent can tell they're done. */
  trailingSilenceMs?: number;
}

/** A message from the agent, once understood. */
export interface InboundMessage extends Omit<AgentEvent, "receivedAt"> {
  /** The session is set up. */
  ready?: boolean;
  /** Something to send straight back. */
  reply?: string | Buffer;
}

// Node's own `WebSocket` takes headers, which the browser's types don't have.
type NodeWebSocket = new (
  url: string,
  options?: { headers?: Record<string, string> },
) => WebSocket;

/** Raw audio over a WebSocket. Extend it for a service with its own messages. */
export abstract class BaseWebSocketConnector extends StreamingConnector {
  protected sendSampleRate: number;
  protected receiveRate: number;
  private readonly trailingSilenceMs: number;
  private socket?: WebSocket;
  /** Half a sample, when a message ended in the middle of one. */
  private halfSample = Buffer.alloc(0);

  constructor(options: BaseWebSocketConnectorOptions = {}) {
    super(options);
    this.sampleRate = options.sampleRate ?? this.sampleRate;
    this.sendSampleRate = this.sampleRate;
    this.receiveRate = this.sampleRate;
    this.trailingSilenceMs = options.trailingSilenceMs ?? 1500;
  }

  protected abstract resolveUrl(): Promise<string>;
  protected abstract encodeAudio(pcm: Buffer): string | Buffer;
  /** `undefined` for a message to ignore. */
  protected abstract decodeMessage(
    data: string | Buffer,
  ): InboundMessage | undefined;

  protected headers(): Record<string, string> | undefined {
    return undefined;
  }
  protected initialMessages(): (string | Buffer)[] {
    return [];
  }
  /** Whether the session is set up as soon as it's connected. */
  protected get isReadyOnConnect(): boolean {
    return false;
  }

  protected get receiveSampleRate(): number {
    return this.receiveRate;
  }

  async connect(): Promise<void> {
    await this.disconnect();
    this.resetCall();
    this.halfSample = Buffer.alloc(0);
    this.sendSampleRate = this.sampleRate;
    this.receiveRate = this.sampleRate;
    const name = this.constructor.name;
    const url = await this.resolveUrl();
    const socket = new (WebSocket as unknown as NodeWebSocket)(url, {
      headers: this.headers(),
    });
    socket.binaryType = "arraybuffer";
    this.socket = socket;

    try {
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(
          () =>
            reject(
              new DeepEvalError(
                `${name} wasn't ready within ${this.connectTimeoutS}s. Check the agent's address and your credentials.`,
              ),
            ),
          this.connectTimeoutS * 1000,
        );
        const settle = (error?: Error) => {
          clearTimeout(timer);
          if (error) reject(error);
          else resolve();
        };
        socket.onopen = () => {
          this.initialMessages().forEach((message) => this.send(message));
          if (this.isReadyOnConnect) settle();
        };
        socket.onmessage = ({ data }) => {
          try {
            this.receive(
              typeof data === "string" ? data : Buffer.from(data),
              settle,
            );
          } catch (error) {
            settle(error as Error);
            logger.warning(`${name} couldn't read a message: ${error}`);
          }
        };
        // Node 22 sends no close event after a connection that was refused.
        socket.onerror = (event) =>
          settle(
            new DeepEvalError(
              `${name} couldn't connect: ${(event as ErrorEvent).message || "unknown error"}. Check the agent's address and your credentials.`,
            ),
          );
        socket.onclose = ({ code, reason }) => {
          settle(
            new DeepEvalError(
              `${name} was disconnected (${[code, reason].filter(Boolean).join(": ")}). Check the agent's address and your credentials.`,
            ),
          );
          if (this.socket === socket) this.endCall();
        };
      });
    } catch (error) {
      await this.disconnect();
      throw error;
    }
  }

  private receive(data: string | Buffer, onReady: () => void): void {
    const message = this.decodeMessage(data);
    if (!message) return;
    const { ready, reply, ...event } = message;
    if (reply !== undefined) this.send(reply);
    if (ready) onReady();
    if (Object.values(event).some((value) => value !== undefined))
      this.events.push({ ...event, receivedAt: now() });
  }

  /** Raw audio can be split anywhere, even between a sample's two bytes. */
  protected readAudio(bytes: Buffer): Int16Array {
    const all = Buffer.concat([this.halfSample, bytes]);
    this.halfSample = Buffer.from(all.subarray(all.length - (all.length % 2)));
    return bytesToSamples(all);
  }

  protected send(message: string | Buffer): void {
    if (this.socket?.readyState !== WebSocket.OPEN) return;
    this.socket.send(
      typeof message === "string" ? message : new Uint8Array(message),
    );
  }

  protected async sendPcm(
    pcm: Pcm,
    { isStopped, isInterruption }: SpeakingOptions = {},
  ): Promise<SentAudio> {
    const sampleRate = this.sendSampleRate;
    const pacer = new RealTimePacer();
    const sendAll = async (part: Pcm) => {
      for (const frame of framesOf(part)) {
        await pacer.next();
        if (this.callEnded || isStopped?.()) return;
        this.send(this.encodeAudio(samplesToBytes(frame)));
      }
    };
    const startedAt = now();
    const samples = resample(pcm, sampleRate);
    await sendAll({ samples, sampleRate });
    const speechEndedAt = isStopped?.()
      ? now()
      : startedAt + samples.length / sampleRate;
    if (!isInterruption)
      await sendAll(silence(this.trailingSilenceMs / 1000, sampleRate));
    return { startedAt, speechEndedAt };
  }

  async disconnect(): Promise<void> {
    const { socket } = this;
    this.socket = undefined;
    socket?.close();
  }
}

export interface WebSocketConnectorOptions
  extends BaseWebSocketConnectorOptions {
  url: string;
  headers?: Record<string, string>;
  /** The key the caller's audio is sent under, in base64. */
  sendKey?: string;
  /** Send the caller's audio as binary messages instead. */
  binaryOutbound?: boolean;
  /** Where the agent's audio is. A dotted key reads nested objects. */
  receiveAudioKey?: string;
  /** Read binary messages as the agent's audio. */
  binaryInbound?: boolean;
  /** Where what the agent said is, if it sends it. */
  receiveTranscriptKey?: string;
  /** Where what the agent heard is, if it sends it. */
  receiveProviderTranscriptKey?: string;
  /** The message type that means the agent is done. */
  turnCompleteType?: string;
  /** Where a message's type is. Defaults to `type`. */
  typeKey?: string;
  /** Sent once connected. */
  initMessages?: (string | Record<string, unknown>)[];
  /** Wait for the agent's first message, or only to be connected. */
  readyOn?: "connect" | "message";
}

/** An agent of your own that takes and returns raw 16-bit audio. */
export class WebSocketConnector extends BaseWebSocketConnector {
  private readonly options: WebSocketConnectorOptions;

  constructor(options: WebSocketConnectorOptions) {
    super(options);
    if (!options.url)
      throw new DeepEvalError("WebSocketConnector needs a 'url'.");
    this.options = options;
  }

  protected async resolveUrl(): Promise<string> {
    return this.options.url;
  }
  protected override headers() {
    return this.options.headers;
  }
  protected override get isReadyOnConnect(): boolean {
    return this.options.readyOn !== "message";
  }
  protected override get signalsTurnComplete(): boolean {
    return this.options.turnCompleteType !== undefined;
  }
  protected override initialMessages(): string[] {
    return (this.options.initMessages ?? []).map((message) =>
      typeof message === "string" ? message : JSON.stringify(message),
    );
  }

  protected encodeAudio(pcm: Buffer): string | Buffer {
    if (this.options.binaryOutbound) return pcm;
    return JSON.stringify({
      [this.options.sendKey ?? "audio"]: pcm.toString("base64"),
    });
  }

  protected decodeMessage(data: string | Buffer): InboundMessage | undefined {
    const { options } = this;
    // Only matters until the connection is ready.
    const ready = true;
    if (typeof data !== "string" && options.binaryInbound)
      return { audio: this.readAudio(data), ready };

    const message = parseObject(data);
    if (!message) return { ready };
    const text = (key?: string) => {
      const value = key ? readPath(message, key) : undefined;
      return typeof value === "string" && value ? value : undefined;
    };
    const audio = text(options.receiveAudioKey ?? "audio");
    return {
      ready,
      audio: audio ? this.readAudio(Buffer.from(audio, "base64")) : undefined,
      transcript: text(options.receiveTranscriptKey),
      providerTranscript: text(options.receiveProviderTranscriptKey),
      turnComplete:
        (options.turnCompleteType !== undefined &&
          readPath(message, options.typeKey ?? "type") ===
            options.turnCompleteType) ||
        undefined,
    };
  }
}

export function parseObject(
  data: string | Buffer,
): Record<string, any> | undefined {
  try {
    const value = JSON.parse(data.toString());
    return value && typeof value === "object" && !Array.isArray(value)
      ? value
      : undefined;
  } catch {
    return undefined;
  }
}

function readPath(message: Record<string, any>, path: string): unknown {
  return path
    .split(".")
    .reduce<any>(
      (value, key) =>
        value && typeof value === "object" ? value[key] : undefined,
      message,
    );
}
