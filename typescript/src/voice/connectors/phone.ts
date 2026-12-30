import { DeepEvalError } from "@/errors";
import type { Audio } from "@/test-case/audio";
import {
  BaseVoiceConnector,
  type ConnectorTurn,
  type StreamingConnector,
} from "@/voice/connectors/base";
import type { DialOptions } from "@/voice/connectors/dialing";
import {
  callPhoneWithLiveKit,
  callSipWithLiveKit,
} from "@/voice/connectors/livekit-sip";
import {
  LiveKitProvider,
  TwilioProvider,
  type SipTransport,
} from "@/voice/connectors/phone-providers";
import { TwilioConnector } from "@/voice/connectors/twilio";
import type { VoiceLine } from "@/voice/line";
import type { AgentSpeech } from "@/voice/turn";

/** A call that's placed by one of several providers. */
abstract class DialedConnector extends BaseVoiceConnector {
  constructor(private call: StreamingConnector) {
    super();
    this.silenceThresholdRms = call.silenceThresholdRms;
  }

  connect(): Promise<void> {
    return this.call.connect();
  }
  exchangeTurn(audio: Audio): Promise<ConnectorTurn> {
    this.call.patienceS = this.patienceS;
    return this.call.exchangeTurn(audio);
  }
  disconnect(): Promise<void> {
    return this.call.disconnect();
  }
  override get callEnded(): boolean {
    return this.call.callEnded;
  }
  override get endReason(): string | undefined {
    return this.call.endReason;
  }
  override get canListen(): boolean {
    return this.call.canListen;
  }
  override hear(startTimeoutS: number): Promise<AgentSpeech | undefined> {
    return this.call.hear(startTimeoutS);
  }
  /** @internal */
  override openLine(): VoiceLine | undefined {
    return this.call.openLine();
  }
  override clone(): this {
    const copy = super.clone();
    copy.call = this.call.clone();
    return copy;
  }
}

export interface PhoneConnectorOptions extends DialOptions {
  /** With the country code, such as `+14155550100`. */
  phoneNumber: string;
  provider: LiveKitProvider | TwilioProvider;
}

/** An agent that answers a phone number. */
export class PhoneConnector extends DialedConnector {
  constructor({ phoneNumber, provider, ...options }: PhoneConnectorOptions) {
    if (provider instanceof LiveKitProvider)
      super(callPhoneWithLiveKit(phoneNumber, provider, options));
    else if (provider instanceof TwilioProvider)
      super(new TwilioConnector(phoneNumber, provider, options));
    else
      throw new DeepEvalError(
        "PhoneConnector needs a 'provider', which is a LiveKitProvider or a TwilioProvider.",
      );
  }
}

export interface SIPConnectorOptions extends DialOptions {
  /** Such as `sip:support@sip.example.com`. */
  sipUri: string;
  provider: LiveKitProvider;
  username?: string;
  password?: string;
  /** For an address that doesn't name one. Defaults to `udp`. */
  transport?: SipTransport;
}

/** An agent that answers a SIP address, with no phone number or trunk. */
export class SIPConnector extends DialedConnector {
  constructor({ sipUri, provider, ...options }: SIPConnectorOptions) {
    if (!(provider instanceof LiveKitProvider))
      throw new DeepEvalError(
        "SIPConnector needs a LiveKitProvider, the only one that can call a SIP address.",
      );
    super(callSipWithLiveKit(sipUri, provider, options));
  }
}
