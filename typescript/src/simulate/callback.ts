import { Turn } from "@/test-case";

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

/** The agent's reply to the last of `turns`, the user's. */
export async function callAgent(
  callback: ModelCallback,
  turns: Turn[],
  threadId: string,
): Promise<Turn> {
  const reply = await callback({
    input: turns[turns.length - 1].content,
    turns: [...turns],
    threadId,
  });
  const turn =
    typeof reply === "string"
      ? new Turn({ role: "assistant", content: reply })
      : reply;
  if (turn?.role !== "assistant" || typeof turn.content !== "string")
    throw new TypeError(
      "Your 'modelCallback' must return the agent's reply, as a string or as `new Turn({ role: \"assistant\", content })`.",
    );
  return turn;
}
