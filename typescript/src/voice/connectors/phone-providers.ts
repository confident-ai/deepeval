export type SipTransport = "udp" | "tcp" | "tls";
export type SipMediaEncryption = "disabled" | "allowed" | "required";

export interface LiveKitProviderOptions {
  /** Defaults to `LIVEKIT_URL`. */
  url?: string;
  /** Defaults to `LIVEKIT_API_KEY`. */
  apiKey?: string;
  /** Defaults to `LIVEKIT_API_SECRET`. */
  apiSecret?: string;
  /** The outbound trunk to call through. Defaults to `LIVEKIT_SIP_OUTBOUND_TRUNK_ID`. */
  trunkId?: string;
  /** The SIP address of a trunk that isn't set up on LiveKit, to use instead. */
  trunkUri?: string;
  trunkUsername?: string;
  trunkPassword?: string;
  /** SIP headers to send with the call. */
  headers?: Record<string, string>;
  /** Defaults to `disabled`. */
  mediaEncryption?: SipMediaEncryption;
}

export interface TwilioProviderOptions {
  /**
   * An `https://` address that leads to `port` on this machine, such as a
   * tunnel's. Twilio streams the audio of its calls to it.
   */
  publicUrl: string;
  /** Defaults to `TWILIO_ACCOUNT_SID`. */
  accountSid?: string;
  /** Defaults to `TWILIO_AUTH_TOKEN`. */
  authToken?: string;
  /** What to listen on. Defaults to `0.0.0.0`, which is every address. */
  host?: string;
  /** Defaults to 8765. */
  port?: number;
}

/** Places calls with your Twilio account. */
export class TwilioProvider {
  constructor(readonly options: TwilioProviderOptions) {}
}

/** Places calls with your LiveKit project. */
export class LiveKitProvider {
  constructor(readonly options: LiveKitProviderOptions = {}) {}
}
