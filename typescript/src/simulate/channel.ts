import type { ConversationalGolden } from "@/dataset/golden";
import { type ConversationalTestCase, Turn } from "@/test-case";

/** How one conversation reaches the agent under test. */
export interface AgentChannel {
  /**
   * Whether time passes for the agent between turns, as it does on a call. It
   * then hears any delay, so work is done ahead where it can be.
   */
  readonly isLive: boolean;
  /** Whether the agent has ended the conversation. */
  readonly hasEnded: boolean;
  /** Why it ended, when that isn't the agent's doing. */
  readonly endReason?: string;
  open(): Promise<void>;
  /** Let the agent speak first. Adds what it said, if anything, to `turns`. */
  listenForGreeting(turns: Turn[]): Promise<void>;
  /**
   * Add what the agent said since its last turn to `turns`. Returns whether
   * there was anything.
   */
  catchUp(turns: Turn[]): Promise<boolean>;
  /**
   * Send the last of `turns`, the user's, and add what follows: the agent's reply,
   * and anything the user said over it. Returns the last thing the agent said.
   * A live user waits `patienceS` for it to begin.
   */
  exchange(turns: Turn[], patienceS?: number): Promise<Turn>;
  /** Release everything, whether or not the conversation succeeded. */
  close(): Promise<void>;
  /** Add what only the channel knows to the finished test case. */
  finish(
    testCase: ConversationalTestCase,
    golden: ConversationalGolden,
    index: number,
  ): Promise<void>;
}

export interface ModelCallbackArgs {
  /** What the simulated user just said. */
  input: string;
  /** The conversation so far, including `input`. */
  turns: Turn[];
  /** The same for every turn of a conversation, and different between them. */
  threadId: string;
}

export type ModelCallback = (
  args: ModelCallbackArgs,
) => Turn | string | Promise<Turn | string>;

/** Calls the agent as a function. */
export class CallbackChannel implements AgentChannel {
  readonly isLive = false;
  readonly hasEnded = false;

  constructor(
    private readonly callback: ModelCallback,
    private readonly threadId: string,
  ) {}

  async open(): Promise<void> {}
  async listenForGreeting(): Promise<void> {}
  async catchUp(): Promise<boolean> {
    return false;
  }
  async close(): Promise<void> {}
  async finish(): Promise<void> {}

  async exchange(turns: Turn[]): Promise<Turn> {
    const reply = await this.callback({
      input: turns[turns.length - 1].content,
      turns: [...turns],
      threadId: this.threadId,
    });
    const turn =
      typeof reply === "string"
        ? new Turn({ role: "assistant", content: reply })
        : reply;
    if (turn?.role !== "assistant" || typeof turn.content !== "string")
      throw new TypeError(
        "Your 'modelCallback' must return the agent's reply, as a string or as `new Turn({ role: \"assistant\", content })`.",
      );
    turns.push(turn);
    return turn;
  }
}
