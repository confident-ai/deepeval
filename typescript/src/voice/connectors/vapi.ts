import { readSetting } from "@/config/settings";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import {
  assertApiKey,
  BaseWebSocketConnector,
  parseObject,
  type BaseWebSocketConnectorOptions,
  type InboundMessage,
} from "@/voice/connectors/websocket";

const logger = getLogger("deepeval.voice.vapi");

const DEFAULT_BASE_URL = "https://api.vapi.ai";

/**
 * The client messages that are read here. Vapi sends both by default, so they
 * only have to be added for an assistant that's told which ones to send.
 */
const REQUIRED_CLIENT_MESSAGES = ["speech-update", "transcript"];

export interface VapiConnectorOptions extends BaseWebSocketConnectorOptions {
  assistantId: string;
  /** Defaults to `VAPI_API_KEY`. */
  apiKey?: string;
  /** Changes to the assistant for this call, such as `variableValues`. */
  assistantOverrides?: Record<string, unknown>;
  /** Defaults to `https://api.vapi.ai`. */
  baseUrl?: string;
}

/** A Vapi assistant, called over Vapi's WebSocket transport. */
export class VapiConnector extends BaseWebSocketConnector {
  private readonly options: VapiConnectorOptions;
  private readonly baseUrl: string;

  constructor(options: VapiConnectorOptions) {
    super(options);
    if (!options.assistantId)
      throw new DeepEvalError("VapiConnector needs an 'assistantId'.");
    this.options = options;
    this.baseUrl = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
  }

  /** `speech-update` ends every turn. */
  protected override get signalsTurnComplete(): boolean {
    return true;
  }

  /** The socket belongs to one call, and has no handshake of its own. */
  protected override get isReadyOnConnect(): boolean {
    return true;
  }

  protected async resolveUrl(): Promise<string> {
    const apiKey = (this.options.apiKey || readSetting("VAPI_API_KEY"))?.trim();
    if (!apiKey)
      throw new DeepEvalError(
        "VapiConnector needs a Vapi API key, to create the call with. Set 'apiKey' or VAPI_API_KEY.",
      );
    assertApiKey("Vapi", apiKey);

    const response = await fetch(`${this.baseUrl}/call`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${apiKey}`,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        assistantId: this.options.assistantId,
        transport: {
          provider: "vapi.websocket",
          audioFormat: {
            format: "pcm_s16le",
            container: "raw",
            sampleRate: this.sampleRate,
          },
        },
        assistantOverrides: this.assistantOverrides(),
      }),
      signal: AbortSignal.timeout(this.connectTimeoutS * 1000),
    });
    const body = await response.text();
    if (!response.ok)
      throw new DeepEvalError(
        `Vapi couldn't create the call (${response.status}): ${body.slice(0, 500)}`,
      );
    const transport = parseObject(body)?.transport;
    const url = transport?.websocketCallUrl;
    if (!url)
      throw new DeepEvalError(
        "Vapi returned no 'transport.websocketCallUrl' for the call. Check that the assistant exists, and that the key can create calls.",
      );
    this.useAudioFormat(transport.audioFormat);
    return url;
  }

  /** Without these messages, turns end late and every reply is transcribed. */
  private assistantOverrides(): Record<string, unknown> | undefined {
    const { assistantOverrides: overrides } = this.options;
    const requested = overrides?.clientMessages;
    if (!Array.isArray(requested)) return overrides;
    return {
      ...overrides,
      clientMessages: [...new Set([...requested, ...REQUIRED_CLIENT_MESSAGES])],
    };
  }

  /** Vapi can settle on another format than the one it was asked for. */
  private useAudioFormat(
    audioFormat: { format?: string; sampleRate?: number } | undefined,
  ): void {
    const { format, sampleRate } = audioFormat ?? {};
    if (format && format !== "pcm_s16le")
      logger.warning(
        `Vapi chose the audio format '${format}' for the call, and only 'pcm_s16le' can be read. The audio will be garbled.`,
      );
    if (Number.isInteger(sampleRate) && sampleRate! > 0) {
      this.sendSampleRate = sampleRate!;
      this.receiveRate = sampleRate!;
    }
  }

  protected encodeAudio(pcm: Buffer): Buffer {
    return pcm;
  }

  protected decodeMessage(data: string | Buffer): InboundMessage | undefined {
    if (typeof data !== "string") return { audio: this.readAudio(data) };
    const payload = parseObject(data);
    // Vapi's webhooks have the same events inside a `message`.
    const message =
      payload?.message && typeof payload.message === "object"
        ? payload.message
        : payload;
    switch (message?.type) {
      case "transcript": {
        // One for each sentence or so, not for the whole turn.
        if (message.transcriptType !== "final") return undefined;
        const text = message.transcript?.trim() || undefined;
        if (message.role === "user") return { providerTranscript: text };
        if (message.role === "assistant") return { transcriptSegment: text };
        return undefined;
      }
      case "speech-update":
        return message.role === "assistant" && message.status === "stopped"
          ? { turnComplete: true }
          : undefined;
      case "user-interrupted":
        return { interrupted: true };
      default:
        return undefined;
    }
  }

  /** Closing the socket alone leaves the call running, and billed. */
  override async disconnect(): Promise<void> {
    this.send(JSON.stringify({ type: "end-call" }));
    await super.disconnect();
  }
}
