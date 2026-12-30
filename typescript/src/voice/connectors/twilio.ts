import { randomUUID } from "node:crypto";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import {
  assertPhoneNumber,
  DialPacer,
  withDialDefaults,
  type DialOptions,
} from "@/voice/connectors/dialing";
import type { TwilioProvider } from "@/voice/connectors/phone-providers";
import {
  streamInstructions,
  streamUrlFor,
  TwilioMediaServer,
  type MediaStream,
} from "@/voice/connectors/twilio-server";
import {
  parseObject,
  SocketConnector,
  type InboundMessage,
} from "@/voice/connectors/websocket";
import { decodeMulaw, encodeMulaw } from "@/voice/mulaw";
import { bytesToSamples } from "@/voice/pcm";
import { now, sleep } from "@/voice/turn";

const logger = getLogger("deepeval.voice.twilio");

const API_URL = "https://api.twilio.com/2010-04-01";
const REQUEST_TIMEOUT_MS = 15_000;
/** What a phone line carries audio at. */
const SAMPLE_RATE = 8000;
const STATUS_POLL_S = 1;

/** Why a call with this status never gets to stream. */
const FAILED_STATUSES: Record<string, string> = {
  busy: "The line is busy, or the call was declined",
  "no-answer": "No answer",
  failed: "The call couldn't be connected",
  canceled: "The call was canceled",
  completed:
    "The call ended before its audio got here. Check that 'publicUrl' leads to this machine",
};

const pacer = new DialPacer();

/** A phone call placed by Twilio, which connects to us with its audio. */
export class TwilioConnector extends SocketConnector {
  private readonly dial: ReturnType<typeof withDialDefaults> & {
    callerId: string;
  };
  private readonly accountSid: string;
  private readonly authToken: string;
  private readonly streamUrl: string;
  private streamSid?: string;
  /** What has to be cleaned up after the call, whether or not it was answered. */
  private callSid?: string;
  private server?: { media: TwilioMediaServer; key: string };

  constructor(
    private readonly phoneNumber: string,
    private readonly provider: TwilioProvider,
    options: DialOptions,
  ) {
    assertPhoneNumber(phoneNumber);
    const dial = withDialDefaults(options);
    super({ ...dial, sampleRate: SAMPLE_RATE });
    const { callerId } = options;
    if (!callerId)
      throw new DeepEvalError(
        "PhoneConnector needs a 'callerId' with TwilioProvider, which is a number on your Twilio account to call from.",
      );
    this.dial = { ...dial, callerId };
    const accountSid =
      provider.options.accountSid || process.env.TWILIO_ACCOUNT_SID;
    const authToken =
      provider.options.authToken || process.env.TWILIO_AUTH_TOKEN;
    if (!accountSid || !authToken)
      throw new DeepEvalError(
        "TwilioProvider needs 'accountSid' and 'authToken', or TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN.",
      );
    this.accountSid = accountSid;
    this.authToken = authToken;
    this.streamUrl = streamUrlFor(provider.options.publicUrl);
  }

  protected override get isReadyOnConnect(): boolean {
    return true;
  }

  protected async openSocket(): Promise<WebSocket> {
    const { host = "0.0.0.0", port = 8765 } = this.provider.options;
    const media = TwilioMediaServer.at(host, port);
    await media.acquire();
    const key = randomUUID();
    this.server = { media, key };
    const arrival = media.expect(key);

    await pacer.wait(this.dial.dialIntervalS);
    try {
      const { sid } = await this.request("/Calls.json", {
        To: this.phoneNumber,
        From: this.dial.callerId,
        Twiml: streamInstructions(this.streamUrl, key),
        Timeout: String(this.dial.ringTimeoutS),
        TimeLimit: String(this.dial.maxCallDurationS),
      });
      this.callSid = sid;
    } catch (error) {
      throw new DeepEvalError(
        `Twilio couldn't call ${this.phoneNumber}: ${(error as Error).message}`,
      );
    }
    const { socket, streamSid } = await this.waitForStream(arrival);
    this.streamSid = streamSid;
    return socket;
  }

  private async waitForStream(
    arrival: Promise<MediaStream>,
  ): Promise<MediaStream> {
    const deadline = now() + this.connectTimeoutS;
    for (;;) {
      const left = deadline - now();
      if (left <= 0)
        throw new DeepEvalError(
          `${this.phoneNumber} didn't answer within ${this.connectTimeoutS}s.`,
        );
      const stream = await Promise.race([
        arrival,
        sleep(Math.min(STATUS_POLL_S, left)),
      ]);
      if (stream) return stream;
      const { status = "" } = await this.request(`/Calls/${this.callSid}.json`);
      if (status in FAILED_STATUSES)
        throw new DeepEvalError(
          `The call to ${this.phoneNumber} failed: ${FAILED_STATUSES[status]}.`,
        );
    }
  }

  /** With `body`, creates or changes what's at `path`. */
  private async request(
    path: string,
    body?: Record<string, string>,
  ): Promise<{ sid?: string; status?: string }> {
    const credentials = `${this.accountSid}:${this.authToken}`;
    const response = await fetch(
      `${API_URL}/Accounts/${encodeURIComponent(this.accountSid)}${path}`,
      {
        method: body ? "POST" : "GET",
        headers: {
          authorization: `Basic ${Buffer.from(credentials).toString("base64")}`,
        },
        body: body && new URLSearchParams(body),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      },
    );
    const answer = parseObject(await response.text());
    if (!response.ok)
      throw new DeepEvalError(
        answer?.message ?? `Twilio answered with ${response.status}.`,
      );
    return answer ?? {};
  }

  protected encodeAudio(pcm: Buffer): string {
    return JSON.stringify({
      event: "media",
      streamSid: this.streamSid,
      media: { payload: encodeMulaw(bytesToSamples(pcm)).toString("base64") },
    });
  }

  protected decodeMessage(data: string | Buffer): InboundMessage | undefined {
    const message = parseObject(data);
    if (message?.event === "stop") this.endCall();
    if (message?.event !== "media") return undefined;
    const { track = "inbound", payload } = message.media ?? {};
    if (track !== "inbound" || !payload) return undefined;
    return { audio: decodeMulaw(Buffer.from(payload, "base64")) };
  }

  override async disconnect(): Promise<void> {
    await super.disconnect();
    const { callSid, server } = this;
    this.callSid = undefined;
    this.server = undefined;
    if (callSid) {
      try {
        await this.request(`/Calls/${callSid}.json`, { Status: "completed" });
      } catch (error) {
        logger.warning(`Couldn't hang up the Twilio call ${callSid}: ${error}`);
      }
    }
    if (server) {
      server.media.forget(server.key);
      await server.media.release();
    }
  }
}
