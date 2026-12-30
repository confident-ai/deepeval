import { getSettings } from "@/config/settings";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import {
  assertApiKey,
  BaseWebSocketConnector,
  parseObject,
  type BaseWebSocketConnectorOptions,
  type InboundMessage,
} from "@/voice/connectors/websocket";
import { now } from "@/voice/turn";

const logger = getLogger("deepeval.voice.elevenlabs");

const DEFAULT_HOST = "api.elevenlabs.io";
// Data-residency workspaces are on hosts of their own.
const REGION_HOSTS: Record<string, string> = {
  us: "api.us.elevenlabs.io",
  eu: "api.eu.residency.elevenlabs.io",
  in: "api.in.residency.elevenlabs.io",
  sg: "api.sg.residency.elevenlabs.io",
};

/** Runs a tool the agent calls on the client. */
export type ClientTool = (parameters: Record<string, any>) => unknown;

export interface ElevenLabsConnectorOptions
  extends BaseWebSocketConnectorOptions {
  agentId: string;
  /** Defaults to `ELEVENLABS_API_KEY`. A public agent needs none. */
  apiKey?: string;
  /** For a workspace with data residency: `us`, `eu`, `in` or `sg`. */
  region?: string;
  clientTools?: Record<string, ClientTool>;
  /** Defaults to 30. */
  clientToolTimeoutS?: number;
  conversationConfigOverride?: Record<string, unknown>;
  dynamicVariables?: Record<string, unknown>;
}

/**
 * An ElevenLabs agent.
 *
 * It only says when it's done if its `agent_response_complete` client event is
 * turned on. Otherwise a pause ends its turn, such as for a tool that runs on
 * their side, which a `turnDetection` of `patient` allows for.
 */
export class ElevenLabsConnector extends BaseWebSocketConnector {
  private readonly options: ElevenLabsConnectorOptions;
  private readonly host: string;
  private toolsRunning = 0;
  private toolSpans: { start: number; end: number }[] = [];
  /** Agents can leave the message out, and waiting for it would take forever. */
  private saysWhenDone = false;

  constructor(options: ElevenLabsConnectorOptions) {
    super(options);
    if (!options.agentId)
      throw new DeepEvalError("ElevenLabsConnector needs an 'agentId'.");
    const region = options.region?.toLowerCase();
    if (region !== undefined && !(region in REGION_HOSTS))
      throw new DeepEvalError(
        `Unknown ElevenLabs region '${options.region}'. Use one of ${Object.keys(REGION_HOSTS).join(", ")}, or leave it out.`,
      );
    this.host = region ? REGION_HOSTS[region] : DEFAULT_HOST;
    this.options = options;
  }

  override async connect(): Promise<void> {
    this.toolsRunning = 0;
    this.toolSpans = [];
    this.saysWhenDone = false;
    await super.connect();
  }

  protected override isHeld(): boolean {
    return this.toolsRunning > 0;
  }

  protected override get signalsTurnComplete(): boolean {
    return this.saysWhenDone;
  }

  protected override heldTimeBetween(from: number, to: number): number {
    return this.toolSpans.reduce(
      (total, { start, end }) =>
        total + Math.max(0, Math.min(end, to) - Math.max(start, from)),
      0,
    );
  }

  protected async resolveUrl(): Promise<string> {
    const query = `agent_id=${encodeURIComponent(this.options.agentId)}`;
    const apiKey = (
      this.options.apiKey ?? getSettings().ELEVENLABS_API_KEY
    )?.trim();
    if (!apiKey) return `wss://${this.host}/v1/convai/conversation?${query}`;

    assertApiKey("ElevenLabs", apiKey);

    // A private agent is reached through a URL signed for one conversation.
    const response = await fetch(
      `https://${this.host}/v1/convai/conversation/get-signed-url?${query}`,
      {
        headers: { "xi-api-key": apiKey },
        signal: AbortSignal.timeout(this.connectTimeoutS * 1000),
      },
    );
    if (!response.ok)
      throw new DeepEvalError(
        `ElevenLabs refused the connection (${response.status}): ${(await response.text()).slice(0, 500)}`,
      );
    const { signed_url: url } = (await response.json()) as {
      signed_url?: string;
    };
    if (!url) throw new DeepEvalError("ElevenLabs returned no signed URL.");
    return url;
  }

  protected override initialMessages(): string[] {
    // An override only works for the fields the agent allows it on.
    const { conversationConfigOverride, dynamicVariables } = this.options;
    return [
      JSON.stringify({
        type: "conversation_initiation_client_data",
        conversation_config_override: conversationConfigOverride,
        dynamic_variables: dynamicVariables,
      }),
    ];
  }

  protected encodeAudio(pcm: Buffer): string {
    return JSON.stringify({ user_audio_chunk: pcm.toString("base64") });
  }

  protected decodeMessage(data: string | Buffer): InboundMessage | undefined {
    const message = parseObject(data);
    switch (message?.type) {
      case "conversation_initiation_metadata": {
        const formats = message.conversation_initiation_metadata_event ?? {};
        this.sendSampleRate = this.rateOf(formats.user_input_audio_format);
        this.receiveRate = this.rateOf(formats.agent_output_audio_format);
        return { ready: true };
      }
      case "audio": {
        const audio = message.audio_event?.audio_base_64;
        if (!audio) return undefined;
        return { audio: this.readAudio(Buffer.from(audio, "base64")) };
      }
      case "agent_response":
        // One turn can have several, such as before and after a tool call.
        return {
          transcriptSegment:
            message.agent_response_event?.agent_response?.trim(),
        };
      case "agent_response_correction":
        return {
          transcriptCorrection:
            message.agent_response_correction_event?.corrected_agent_response?.trim(),
        };
      case "client_error":
        logger.warning(
          `ElevenLabs reported an error: ${message.error_event?.message ?? JSON.stringify(message.error_event)}`,
        );
        return undefined;
      case "user_transcript":
        return {
          providerTranscript:
            message.user_transcription_event?.user_transcript?.trim(),
        };
      case "interruption":
        return { interrupted: true };
      case "agent_response_complete":
        this.saysWhenDone = true;
        return { turnComplete: true };
      case "ping":
        return {
          reply: JSON.stringify({
            type: "pong",
            event_id: message.ping_event?.event_id,
          }),
        };
      case "client_tool_call":
        void this.runTool(message.client_tool_call ?? {});
        return undefined;
      default:
        return undefined;
    }
  }

  /** From a name such as `pcm_16000`. */
  private rateOf(format: string | undefined): number {
    if (!format) return this.sampleRate;
    const rate = /^pcm_(\d+)$/.exec(format)?.[1];
    if (!rate)
      throw new DeepEvalError(
        `The ElevenLabs agent uses the audio format '${format}'. Set its input and output formats to PCM.`,
      );
    return Number(rate);
  }

  /** The agent waits for a result, so there always has to be one. */
  private async runTool(call: {
    tool_name?: string;
    tool_call_id?: string;
    parameters?: Record<string, any>;
  }): Promise<void> {
    const { tool_name: name = "", tool_call_id: id, parameters } = call;
    this.toolsRunning++;
    const start = now();
    let result: unknown;
    let isError = false;
    try {
      const tool = this.options.clientTools?.[name];
      if (!tool) {
        logger.warning(
          `The agent called the client tool '${name}', which isn't in 'clientTools'.`,
        );
        throw new Error(`There's no client tool named '${name}'.`);
      }
      result = await withTimeout(
        async () => tool({ tool_call_id: id, ...parameters }),
        this.options.clientToolTimeoutS ?? 30,
        `The client tool '${name}'`,
      );
    } catch (error) {
      result = (error as Error)?.message ?? String(error);
      isError = true;
    } finally {
      this.toolsRunning = Math.max(0, this.toolsRunning - 1);
      this.toolSpans.push({ start, end: now() });
    }
    this.send(
      toolResult(
        id,
        result ?? `Client tool ${name} was called successfully.`,
        isError,
      ),
    );
  }
}

/** ElevenLabs only takes a result as text. */
function toolResult(
  id: string | undefined,
  result: unknown,
  isError: boolean,
): string {
  let text: string | undefined;
  try {
    text = typeof result === "string" ? result : JSON.stringify(result);
  } catch {
    // Such as an object that contains itself.
  }
  return JSON.stringify({
    type: "client_tool_result",
    tool_call_id: id,
    result: text ?? String(result),
    is_error: isError,
  });
}

async function withTimeout<T>(
  run: () => Promise<T>,
  seconds: number,
  what: string,
): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      run(),
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(
          () => reject(new Error(`${what} took longer than ${seconds}s.`)),
          seconds * 1000,
        );
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}
