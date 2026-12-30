import { DeepEvalError } from "@/errors";
import type { StreamingConnectorOptions } from "@/voice/connectors/base";
import { now, sleep } from "@/voice/turn";

/** What every call that's dialed can be given. */
export interface DialOptions extends StreamingConnectorOptions {
  /** What the agent sees calling. */
  callerId?: string;
  /** How long to let it ring. Defaults to 45. */
  ringTimeoutS?: number;
  /** Defaults to 1800. */
  maxCallDurationS?: number;
  /**
   * How far apart calls are placed. Carriers turn down ones that come too close
   * together. Defaults to 1.
   */
  dialIntervalS?: number;
}

/** How long the audio of a call can take to arrive, once it's answered. */
const ANSWER_MARGIN_S = 15;

export function withDialDefaults<T extends DialOptions>(options: T) {
  const ringTimeoutS = options.ringTimeoutS ?? 45;
  return {
    ...options,
    ringTimeoutS,
    maxCallDurationS: options.maxCallDurationS ?? 30 * 60,
    dialIntervalS: options.dialIntervalS ?? 1,
    // Agents on the phone pause for longer than ones on the web.
    turnDetection: options.turnDetection ?? "patient",
    connectTimeoutS: options.connectTimeoutS ?? ringTimeoutS + ANSWER_MARGIN_S,
  };
}

/** Keeps the calls of a whole process apart. */
export class DialPacer {
  private nextAt = 0;

  async wait(intervalS: number): Promise<void> {
    const current = now();
    const at = Math.max(current, this.nextAt);
    this.nextAt = at + intervalS;
    if (at > current) await sleep(at - current);
  }
}

export function assertPhoneNumber(phoneNumber: string): void {
  if (!/^\+[1-9]\d{1,14}$/.test(phoneNumber))
    throw new DeepEvalError(
      `'${phoneNumber}' isn't a phone number in E.164 format. Write it with the country code, such as +14155550100.`,
    );
}
