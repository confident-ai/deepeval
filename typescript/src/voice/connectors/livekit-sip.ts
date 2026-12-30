import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import { importOptional } from "@/models/utils";
import {
  assertPhoneNumber,
  DialPacer,
  withDialDefaults,
  type DialOptions,
} from "@/voice/connectors/dialing";
import { LiveKitConnector } from "@/voice/connectors/livekit";
import type * as LiveKit from "@/voice/connectors/livekit-types";
import type {
  LiveKitProvider,
  SipTransport,
} from "@/voice/connectors/phone-providers";

const logger = getLogger("deepeval.voice.livekit");

const CALLEE_IDENTITY = "callee";
/** How much longer than it rings the request to place a call can take. */
const REQUEST_MARGIN_S = 5;

// LiveKit's own numbers for these, from `livekit_sip.proto`.
const TRANSPORTS: Record<SipTransport, number> = { udp: 1, tcp: 2, tls: 3 };
const ENCRYPTION = { disabled: 0, allowed: 1, required: 2 };

const NO_ANSWER = "No answer";
const BUSY = "The line is busy, or the call was declined";
const UNREACHABLE = "The number can't be reached";
const SIP_STATUSES: Record<string, string> = {
  404: UNREACHABLE,
  408: NO_ANSWER,
  480: NO_ANSWER,
  484: UNREACHABLE,
  486: BUSY,
  603: BUSY,
};

const pacer = new DialPacer();

interface SipUri {
  user: string;
  /** With its port, if it has one. */
  hostname: string;
  transport?: SipTransport;
}

interface Dial extends DialOptions {
  /** What to call it in an error. */
  address: string;
  callTo: string;
  trunkId?: string;
  trunk?: {
    hostname: string;
    transport: SipTransport;
    username?: string;
    password?: string;
  };
}

function parseSipUri(uri: string, example: string): SipUri {
  const match =
    /^(sips?):([^\s@:;]+)@([a-z0-9.-]+)(:\d{1,5})?(?:;transport=(udp|tcp|tls))?$/i.exec(
      uri,
    );
  if (!match)
    throw new DeepEvalError(
      `'${uri}' isn't a SIP address. Write it like ${example}.`,
    );
  const [, scheme, user, host, port = "", transport] = match;
  return {
    user,
    hostname: host.toLowerCase() + port,
    transport: (transport?.toLowerCase() ??
      (scheme.toLowerCase() === "sips" ? "tls" : undefined)) as
      | SipTransport
      | undefined,
  };
}

/** Another side that's called into the LiveKit room, instead of being in it. */
class LiveKitDialConnector extends LiveKitConnector {
  private readonly dial: Dial & ReturnType<typeof withDialDefaults>;
  private roomToDelete?: string;

  constructor(
    dial: Dial,
    private readonly provider: LiveKitProvider,
  ) {
    const { url, apiKey, apiSecret, mediaEncryption } = provider.options;
    const withDefaults = withDialDefaults(dial);
    super({
      ...withDefaults,
      url,
      apiKey,
      apiSecret,
      agentIdentity: CALLEE_IDENTITY,
    });
    this.dial = withDefaults;
    // Nothing on the phone sends one.
    this.transcriptGraceS = 0;
    if (mediaEncryption !== undefined && !(mediaEncryption in ENCRYPTION))
      throw new DeepEvalError(
        `Unknown 'mediaEncryption' '${mediaEncryption}'. Use one of ${Object.keys(ENCRYPTION).join(", ")}.`,
      );
  }

  protected override async afterJoin(roomName: string): Promise<void> {
    const { dial, provider } = this;
    await pacer.wait(dial.dialIntervalS);
    const { url, apiKey, apiSecret } = this.options;
    const server = await this.loadServer();
    this.roomToDelete = roomName;
    try {
      await new server.SipClient(
        url as string,
        apiKey,
        apiSecret,
      ).createSipParticipant(
        dial.trunkId ?? "",
        dial.callTo,
        roomName,
        {
          fromNumber: dial.callerId,
          participantIdentity: CALLEE_IDENTITY,
          participantName: dial.address,
          headers: provider.options.headers,
          ringingTimeout: dial.ringTimeoutS,
          maxCallDuration: dial.maxCallDurationS,
          krispEnabled: true,
          waitUntilAnswered: true,
          media: {
            encryption:
              ENCRYPTION[provider.options.mediaEncryption ?? "disabled"],
          },
          timeout: dial.ringTimeoutS + REQUEST_MARGIN_S,
        },
        dial.trunk && {
          hostname: dial.trunk.hostname,
          transport: TRANSPORTS[dial.trunk.transport],
          authUsername: dial.trunk.username ?? "",
          authPassword: dial.trunk.password ?? "",
        },
      );
    } catch (error) {
      throw new DeepEvalError(
        `The call to ${dial.address} failed: ${describeDialError(error)}.`,
      );
    }
  }

  protected override describeNoAgent(): string {
    return `The call to ${this.dial.address} was answered, but no audio came from it within ${this.connectTimeoutS}s.`;
  }

  private loadServer(): Promise<LiveKit.Server> {
    return importOptional("livekit-server-sdk", "LiveKitProvider");
  }

  /** Leaving the room alone would leave the other side on the line. */
  override async disconnect(): Promise<void> {
    await super.disconnect();
    const roomName = this.roomToDelete;
    this.roomToDelete = undefined;
    if (!roomName) return;
    try {
      const { url, apiKey, apiSecret } = this.options;
      const server = await this.loadServer();
      await new server.RoomServiceClient(
        url as string,
        apiKey,
        apiSecret,
      ).deleteRoom(roomName);
    } catch (error) {
      logger.warning(
        `Couldn't delete the LiveKit room '${roomName}' of the call: ${error}`,
      );
    }
  }
}

function describeDialError(error: any): string {
  const { sip_status_code: code, sip_status: status } = error?.metadata ?? {};
  const why = SIP_STATUSES[code] ?? status ?? error?.message ?? String(error);
  return String(why).replace(/\.$/, "");
}

export function callPhoneWithLiveKit(
  phoneNumber: string,
  provider: LiveKitProvider,
  options: DialOptions,
): LiveKitConnector {
  assertPhoneNumber(phoneNumber);
  const { trunkUri, trunkUsername, trunkPassword } = provider.options;
  const dial: Dial = { ...options, address: phoneNumber, callTo: phoneNumber };
  if (trunkUri !== undefined) {
    const uri = parseSipUri(trunkUri, "sip:outbound@trunk.example.com");
    dial.trunk = {
      hostname: uri.hostname,
      transport: uri.transport ?? "udp",
      username: trunkUsername,
      password: trunkPassword,
    };
  } else {
    dial.trunkId =
      provider.options.trunkId || process.env.LIVEKIT_SIP_OUTBOUND_TRUNK_ID;
    if (!dial.trunkId)
      throw new DeepEvalError(
        "LiveKitProvider needs an outbound SIP trunk to call a phone number. Set 'trunkId' or LIVEKIT_SIP_OUTBOUND_TRUNK_ID, or 'trunkUri'.",
      );
  }
  return new LiveKitDialConnector(dial, provider);
}

export interface SipCall extends DialOptions {
  username?: string;
  password?: string;
  /** For an address that doesn't have one in it. */
  transport?: SipTransport;
}

export function callSipWithLiveKit(
  sipUri: string,
  provider: LiveKitProvider,
  { username, password, transport = "udp", ...options }: SipCall,
): LiveKitConnector {
  const uri = parseSipUri(sipUri, "sip:agent@example.com");
  if (provider.options.trunkId || provider.options.trunkUri)
    throw new DeepEvalError(
      "SIPConnector calls the address directly, without a trunk. Leave out LiveKitProvider's 'trunkId' and 'trunkUri'.",
    );
  if (!(transport in TRANSPORTS))
    throw new DeepEvalError(
      `Unknown 'transport' '${transport}'. Use one of ${Object.keys(TRANSPORTS).join(", ")}.`,
    );
  return new LiveKitDialConnector(
    {
      ...options,
      // LiveKit doesn't place a SIP call without one.
      callerId: options.callerId ?? "deepeval",
      address: sipUri,
      callTo: uri.user,
      trunk: {
        hostname: uri.hostname,
        transport: uri.transport ?? transport,
        username,
        password,
      },
    },
    provider,
  );
}
