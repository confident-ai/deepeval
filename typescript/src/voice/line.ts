import { FRAME_MS, type Pcm } from "@/voice/pcm";
import {
  now,
  type AgentEvent,
  type AgentEventQueue,
  type AgentSpeech,
} from "@/voice/turn";

export interface SpeakingOptions {
  /** Checked as it's sent, to stop partway. */
  isStopped?: () => boolean;
  /** Said over the agent, so with no silence after it to say it's done. */
  isInterruption?: boolean;
}

export interface SentAudio {
  startedAt: number;
  /** When the caller stopped speaking, which any silence sent after isn't. */
  speechEndedAt: number;
}

/** A call where both sides can be heard at once, so either can interrupt. */
export interface VoiceLine {
  /** What the agent says, as the caller hears it. */
  readonly playback: Playback;
  readonly sampleRate: number;
  readonly silenceThresholdRms: number;
  readonly endOfTurnSilenceMs: number;
  readonly maxTurnTimeoutS: number;
  /** Whether the agent says when it's done, so that silence is only a pause. */
  signalsTurnComplete(): boolean;
  /** Whether the agent is silent because it's waiting on us. */
  isHeld(): boolean;
  heldTimeBetween(start: number, end: number): number;
  /**
   * Take the caller's turn. The agent's reply is then in `playback`. `cutOff` is
   * what it had begun to say before that, and gave up on.
   */
  say(pcm: Pcm): Promise<SentAudio & { cutOff?: AgentSpeech }>;
  /** Talk over the agent. */
  interrupt(pcm: Pcm, isStopped: () => boolean): Promise<SentAudio>;
}

/**
 * Gives the agent's audio at the speed it's spoken. It can arrive much faster,
 * and what the caller hasn't heard yet is what an interruption cuts off.
 */
export class Playback {
  private waiting: AgentEvent[] = [];
  private playedUntil = 0;

  constructor(
    private readonly queue: AgentEventQueue,
    private readonly sampleRate: number,
  ) {}

  /** What's heard next, or `undefined` if nothing is within `seconds`. */
  async next(seconds: number): Promise<AgentEvent | undefined> {
    const until = now() + seconds;
    for (;;) {
      this.queue.drain().forEach((event) => this.add(event));
      const current = now();
      const [first] = this.waiting;
      const due = first?.audio ? first.receivedAt : current;
      if (first && due <= current) return this.waiting.shift();
      if (current >= until) return undefined;
      const arrived = await this.queue.take(
        Math.min(first ? due : until, until) - current,
      );
      if (arrived) this.add(arrived);
    }
  }

  /** Leave what hasn't been heard for whoever listens next. */
  putBack(): void {
    for (const event of this.waiting.reverse()) this.queue.putBack(event);
    this.forget();
  }

  /** Drop everything that hasn't been heard. */
  clear(): void {
    this.queue.drain();
    this.forget();
  }

  private forget(): void {
    this.waiting = [];
    // Else the next reply is only heard once this one would have been over.
    this.playedUntil = 0;
  }

  private add(event: AgentEvent): void {
    if (event.interrupted) {
      // The agent stopped, so the rest of what it sent is never heard.
      this.waiting = [
        ...this.waiting.filter((each) => !each.audio && !each.turnComplete),
        event,
      ];
      this.playedUntil = now();
      return;
    }
    const { audio, turnComplete, callEnded, ...text } = event;
    this.waiting.push(text);
    const size = Math.max(1, Math.floor((this.sampleRate * FRAME_MS) / 1000));
    for (let from = 0; audio && from < audio.length; from += size) {
      const frame = audio.subarray(from, from + size);
      const startsAt = Math.max(this.playedUntil, event.receivedAt);
      this.playedUntil = startsAt + frame.length / this.sampleRate;
      this.waiting.push({ audio: frame, receivedAt: startsAt });
    }
    // After the audio it came with, which was the last of it.
    if (turnComplete || callEnded)
      this.waiting.push({
        receivedAt: event.receivedAt,
        turnComplete,
        callEnded,
      });
  }
}
