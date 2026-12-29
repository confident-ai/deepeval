import type { ConversationalGolden } from "@/dataset/golden";
import type { Turn } from "@/test-case";

export interface Decision {
  shouldEnd: boolean;
  reason?: string;
}

/** What a `stoppingController` can decide from. */
export interface StoppingContext {
  turns: Turn[];
  golden: ConversationalGolden;
  /** The golden's position in the list being simulated. */
  index: number;
  threadId: string;
  /** How many user turns have been simulated so far. */
  simulatedUserTurns: number;
  maxUserSimulations: number;
  lastUserTurn?: Turn;
  lastAssistantTurn?: Turn;
}

/** Anything it returns other than `end()` carries on. */
export type StoppingController = (
  context: StoppingContext,
) => Decision | void | Promise<Decision | void>;

export const proceed = (): Decision => ({ shouldEnd: false });

export const end = (reason?: string): Decision => ({
  shouldEnd: true,
  reason,
});
