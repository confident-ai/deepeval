import { randomUUID } from "crypto";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import {
  decodeFrame,
  encodeAudioFrame,
  encodeMessageFrame,
  type PipecatFrame,
} from "@/voice/connectors/pipecat-frames";
import {
  BaseWebSocketConnector,
  parseObject,
  type BaseWebSocketConnectorOptions,
  type InboundMessage,
} from "@/voice/connectors/websocket";
import { bytesToSamples, decodeWav, downmix, resample } from "@/voice/pcm";

const logger = getLogger("deepeval.voice.pipecat");

/** What Pipecat listens at by default. */
const DEFAULT_AGENT_SAMPLE_RATE = 16000;

const RTVI_LABEL = "rtvi-ai";
const RTVI_PROTOCOL_VERSION = "2.1.0";

export interface PipecatConnectorOptions extends BaseWebSocketConnectorOptions {
  /** Where the pipeline's WebSocket transport is served. */
  url: string;
  headers?: Record<string, string>;
  /**
   * The pipeline's `audio_in_sample_rate`, since Pipecat doesn't convert what
   * it's sent. Defaults to 16000.
   */
  agentSampleRate?: number;
  /**
   * Send RTVI's `client-ready` once connected, which some pipelines wait for
   * before they greet or listen. Defaults to true.
   */
  clientReady?: boolean;
}

/**
 * A Pipecat pipeline, over its WebSocket transport.
 *
 * It only says when it's done if it runs an `RTVIProcessor`. Otherwise a pause
 * ends its turn.
 */
export class PipecatConnector extends BaseWebSocketConnector {
  private readonly options: PipecatConnectorOptions;
  /** Not every pipeline does, and waiting for it would take forever. */
  private saysWhenDone = false;
  private hasWarned = false;

  constructor(options: PipecatConnectorOptions) {
    super(options);
    if (!options.url)
      throw new DeepEvalError("PipecatConnector needs a 'url'.");
    this.options = options;
  }

  override async connect(): Promise<void> {
    this.saysWhenDone = false;
    await super.connect();
  }

  protected override get signalsTurnComplete(): boolean {
    return this.saysWhenDone;
  }

  protected override get isReadyOnConnect(): boolean {
    return true;
  }

  protected async resolveUrl(): Promise<string> {
    this.sendSampleRate =
      this.options.agentSampleRate ?? DEFAULT_AGENT_SAMPLE_RATE;
    return this.options.url;
  }

  protected override headers() {
    return this.options.headers;
  }

  protected override initialMessages(): Buffer[] {
    if (this.options.clientReady === false) return [];
    return [
      encodeMessageFrame({
        label: RTVI_LABEL,
        type: "client-ready",
        id: randomUUID().replace(/-/g, ""),
        data: {
          version: RTVI_PROTOCOL_VERSION,
          about: { library: "deepeval" },
        },
      }),
    ];
  }

  protected encodeAudio(pcm: Buffer): Buffer {
    return encodeAudioFrame(pcm, this.sendSampleRate);
  }

  protected decodeMessage(data: string | Buffer): InboundMessage | undefined {
    if (typeof data === "string") {
      this.warnOfOtherSerializer();
      return undefined;
    }
    let frame: PipecatFrame | undefined;
    try {
      frame = decodeFrame(data);
    } catch {
      this.warnOfOtherSerializer();
      return undefined;
    }
    switch (frame?.kind) {
      case "audio":
        return this.readFrame(frame);
      case "message":
        return this.readRtvi(frame.data);
      case "interruption":
        return { interrupted: true };
      case "transcription":
        // Of the caller, by the pipeline's own speech-to-text model.
        return { providerTranscript: frame.text.trim() || undefined };
      default:
        // A `text` frame doesn't say whose words it has.
        return undefined;
    }
  }

  private warnOfOtherSerializer(): void {
    if (this.hasWarned) return;
    this.hasWarned = true;
    logger.warning(
      "PipecatConnector received a message that isn't one of Pipecat's protobuf frames, which its WebSocket transports use by default. For a pipeline with another serializer, use a WebSocketConnector instead.",
    );
  }

  private readFrame({
    audio,
    sampleRate = this.receiveRate,
    channels = 1,
  }: PipecatFrame & { kind: "audio" }): InboundMessage | undefined {
    if (audio.length === 0) return undefined;
    // With `add_wav_header`, each frame is a WAV of its own.
    const isWav = audio.toString("latin1", 0, 4) === "RIFF";
    const pcm = isWav
      ? decodeWav(audio)
      : {
          samples: downmix(bytesToSamples(audio), channels || 1),
          sampleRate: sampleRate || this.receiveRate,
        };
    // Only the frames say what rate the pipeline talks at.
    return { audio: resample(pcm, this.receiveRate) };
  }

  private readRtvi(data: string): InboundMessage | undefined {
    const message = parseObject(data);
    if (message?.label !== RTVI_LABEL) return undefined;
    switch (message.type) {
      case "bot-stopped-speaking":
        this.saysWhenDone = true;
        return { turnComplete: true };
      case "bot-interrupted":
        return { interrupted: true };
      case "bot-transcription":
        // One for each sentence.
        return { transcriptSegment: message.data?.text?.trim() || undefined };
      default:
        return undefined;
    }
  }
}
