// A caller who talks over the agent, by the rules of Python's `voice/duplex.py`
// and `voice/floor_control.py`.

import type { InterruptionBehavior } from "@/dataset/persona";
import { getLogger } from "@/logger";
import { Turn } from "@/test-case";
import type { VoiceLine } from "@/voice/line";
import {
  concatSamples,
  rms,
  secondsOf,
  silence,
  toAudio,
  type Pcm,
} from "@/voice/pcm";
import {
  EMPTY_TURN_GRACE_S,
  now,
  type AgentEvent,
  type AgentSpeech,
} from "@/voice/turn";

const logger = getLogger("deepeval.voice.interruption");

/** How long the agent gets to talk before the caller cuts in. */
const LEAD_S = 0.6;
/** How quiet the agent has to be to have given way. */
const GAVE_WAY_MS = 300;
/** How often to look at the time while nothing is heard. */
const POLL_S = 0.05;
/** Further behind than this, the agent isn't where it was heard to be. */
const MAX_LAG_S = 0.1;
/** Transcribers can miss a word that's cut off without silence after it. */
const TRANSCRIPTION_PAD_S = 0.3;
/** Anything shorter that the caller cut off isn't worth a turn. */
const MIN_CUT_OFF_S = 0.2;

interface Persistence {
  /** How long the caller talks over an agent that goes on. */
  holdMs: number;
  /** How quiet the agent has to go for the caller to try again. */
  retryAfterMs?: [min: number, max: number];
}

const PERSISTENCE: Record<InterruptionBehavior["overlap"], Persistence> = {
  yield: { holdMs: 350 },
  adaptive: { holdMs: 2000, retryAfterMs: [1000, 2000] },
  insist: { holdMs: 5000, retryAfterMs: [500, 900] },
};

/** Decides when the caller cuts in, through a whole call. */
export class Interrupter {
  readonly persistence: Persistence;
  /** Set once the agent has talked over the caller. */
  isFrustrated = false;
  private repliesLeft: number;

  constructor(private readonly behavior: InterruptionBehavior) {
    this.persistence = PERSISTENCE[behavior.overlap];
    this.repliesLeft = this.draw();
  }

  private draw(): number {
    const [fewest, most] = this.behavior.every;
    return fewest + Math.floor(Math.random() * (most - fewest + 1));
  }

  get cutsInNext(): boolean {
    return this.repliesLeft <= 1;
  }

  /** Whether to cut in on the reply that just began. */
  replyBegan(): boolean {
    this.repliesLeft = Math.max(0, this.repliesLeft - 1);
    return this.repliesLeft === 0;
  }

  /** Until then, one that found nothing to cut into is owed to the next reply. */
  cutIn(): void {
    this.repliesLeft = this.draw();
  }
}

/** What the caller cuts in with, written before the reply begins. */
export interface Interjection {
  content: string;
  pcm: Pcm;
}

export interface InterruptibleReplyOptions {
  line: VoiceLine;
  interrupter: Interrupter;
  /** The conversation, which what's said is added to. */
  turns: Turn[];
  /** When the caller stopped speaking. */
  askedAt: number;
  /** What the agent gave up on saying when the caller spoke. */
  cutOff?: AgentSpeech;
  interjection?: Promise<Interjection | undefined>;
  /** How long the caller waits for the agent to begin. */
  patienceS?: number;
  transcribe(pcm: Pcm): Promise<string>;
  /** Seconds since the call began. */
  inCall(at: number): number;
}

/** The agent's reply, as far as it has been heard. */
interface Reply {
  /** Where it goes in the conversation. */
  index: number;
  /** When what it answers was said. */
  askedAt: number;
  startedAt?: number;
  speakingUntil: number;
  frames: Int16Array[];
  /** How many of `frames` there are up to the last sound. */
  voicedFrames: number;
  transcript?: string;
  segments: string[];
  heard: string[];
  /** Whether it's one to cut in on. */
  isScheduled: boolean;
  interruptedAt?: number;
}

/** The caller talking over the agent. */
interface Overlap {
  interjection: Interjection;
  startedAt: number;
  turn: Turn;
  isStopped: boolean;
}

/**
 * Hear the agent's reply out, cutting in on it when it's time to. Returns the
 * last thing the agent said, or `undefined` if it said nothing.
 */
export async function hearInterruptibly(
  options: InterruptibleReplyOptions,
): Promise<Turn | undefined> {
  const exchange = new InterruptibleExchange(options);
  try {
    return await exchange.run();
  } finally {
    await exchange.finish();
  }
}

class InterruptibleExchange {
  private reply: Reply;
  private overlap?: Overlap;
  /** What the caller gave up on saying, to try once more. */
  private abandoned?: { interjection: Interjection; retryAfterMs: number };
  private hasRetried = false;
  private ready?: Interjection;
  private deadline: number;
  /** When what was heard last was said. */
  private heardUntil = 0;
  private last?: Turn;
  private cutOff?: Turn;
  /** Speaking and transcribing, which listening doesn't stop for. */
  private readonly inBackground: Promise<void>[] = [];

  constructor(private readonly options: InterruptibleReplyOptions) {
    this.recordCutOff();
    this.reply = this.nextReply(options.askedAt);
    this.deadline = now() + options.line.maxTurnTimeoutS;
    options.interjection?.then(
      (interjection) => (this.ready = interjection),
      (error) => logger.error(`Couldn't write an interruption: ${error}`),
    );
  }

  async run(): Promise<Turn | undefined> {
    const { line } = this.options;
    for (;;) {
      const event = await line.playback.next(POLL_S);
      if (event?.error) throw event.error;
      // Timed by when it's heard, in case this has fallen behind. Anything else
      // would look like a silence.
      const at = event ? Math.max(this.heardUntil, event.receivedAt) : now();
      this.heardUntil = at;
      if (event) this.hear(event, at);
      if (
        event?.callEnded ||
        now() >= this.deadline ||
        this.hasLostPatience(at)
      ) {
        this.record({ isUnfinished: !event?.callEnded });
        return this.last ?? this.cutOff;
      }
      if (line.isHeld()) {
        // Waiting on us isn't the agent's own silence.
        this.reply.speakingUntil = Math.max(this.reply.speakingUntil, at);
        this.deadline = Math.max(this.deadline, at + line.maxTurnTimeoutS);
      }
      this.cutInIfDue(at);
      this.settleOverlap(
        at,
        Boolean(event?.interrupted || event?.turnComplete),
      );
      if (this.isOver(at, event)) {
        this.record({});
        return this.last ?? this.cutOff;
      }
    }
  }

  async finish(): Promise<void> {
    if (this.overlap) this.overlap.isStopped = true;
    this.options.line.playback.putBack();
    await Promise.all(this.inBackground);
  }

  private nextReply(askedAt: number): Reply {
    return {
      index: this.options.turns.length,
      askedAt,
      speakingUntil: 0,
      frames: [],
      voicedFrames: 0,
      segments: [],
      heard: [],
      isScheduled: false,
    };
  }

  private hear(event: AgentEvent, at: number): void {
    const { reply } = this;
    const { line, interrupter } = this.options;
    if (event.transcript) reply.transcript = event.transcript;
    // The text of a reply that was cut off can come after it.
    if (event.transcriptSegment && !(this.last && !reply.startedAt))
      reply.segments.push(event.transcriptSegment);
    if (event.providerTranscript) reply.heard.push(event.providerTranscript);
    if (!event.audio) return;

    const isVoiced = rms(event.audio) >= line.silenceThresholdRms;
    if (isVoiced) {
      if (reply.startedAt === undefined) {
        reply.startedAt = at;
        reply.isScheduled = interrupter.replyBegan();
      }
      reply.speakingUntil = at + event.audio.length / line.sampleRate;
    }
    if (reply.startedAt === undefined) return;
    reply.frames.push(event.audio);
    if (isVoiced) reply.voicedFrames = reply.frames.length;
  }

  // ==========================================
  // Interrupting
  // ==========================================

  private cutInIfDue(at: number): void {
    const { reply, ready } = this;
    if (this.overlap || now() - at > MAX_LAG_S) return;
    if (
      ready &&
      reply.isScheduled &&
      reply.startedAt !== undefined &&
      reply.interruptedAt === undefined &&
      at - reply.startedAt >= LEAD_S &&
      at < reply.speakingUntil
    ) {
      this.ready = undefined;
      reply.isScheduled = false;
      this.options.interrupter.cutIn();
      this.talkOver(ready, at);
      return;
    }
    const { abandoned } = this;
    if (abandoned && this.quietMs(at) >= abandoned.retryAfterMs) {
      this.abandoned = undefined;
      this.hasRetried = true;
      this.talkOver(abandoned.interjection, at);
    }
  }

  private talkOver(interjection: Interjection, startedAt: number): void {
    const { line, turns, interrupter, inCall } = this.options;
    const { content, pcm } = interjection;
    // The metadata's names are Python's, since either SDK can read them.
    const turn = new Turn({
      role: "user",
      content,
      metadata: {
        barge_in: true,
        ...(interrupter.isFrustrated && { frustrated: true }),
      },
    });
    turns.push(turn);
    const overlap = { interjection, startedAt, turn, isStopped: false };
    this.overlap = overlap;
    this.reply.interruptedAt = startedAt;
    const speak = async () => {
      const sent = await line.interrupt(pcm, () => overlap.isStopped);
      const spoken = overlap.isStopped
        ? Math.ceil((sent.speechEndedAt - sent.startedAt) * pcm.sampleRate)
        : pcm.samples.length;
      turn.audio = toAudio(
        { ...pcm, samples: pcm.samples.slice(0, spoken) },
        inCall(sent.startedAt),
      );
    };
    this.inBackground.push(
      speak().catch((error) =>
        logger.error(`Couldn't interrupt the agent: ${error}`),
      ),
    );
  }

  /** One of the two has to give way. */
  private settleOverlap(at: number, hasStopped: boolean): void {
    const { overlap, reply } = this;
    if (!overlap) return;
    const { line, interrupter } = this.options;
    const quietMs = Math.min(GAVE_WAY_MS, line.endOfTurnSilenceMs);
    if (hasStopped || this.quietMs(at) >= quietMs) {
      this.record({ interrupted: reply.speakingUntil > overlap.startedAt });
      const saidBy = overlap.startedAt + secondsOf(overlap.interjection.pcm);
      this.reply = this.nextReply(saidBy);
      this.deadline = saidBy + line.maxTurnTimeoutS;
      this.overlap = undefined;
      return;
    }
    const { holdMs, retryAfterMs } = interrupter.persistence;
    if ((at - overlap.startedAt) * 1000 < holdMs) return;
    overlap.isStopped = true;
    interrupter.isFrustrated = true;
    overlap.turn.metadata = { ...overlap.turn.metadata, frustrated: true };
    this.overlap = undefined;
    if (retryAfterMs && !this.hasRetried) {
      const [min, max] = retryAfterMs;
      this.abandoned = {
        interjection: overlap.interjection,
        retryAfterMs: min + Math.random() * (max - min),
      };
    }
  }

  // ==========================================
  // The reply
  // ==========================================

  private hasLostPatience(at: number): boolean {
    const { line, patienceS } = this.options;
    const { startedAt, askedAt } = this.reply;
    return (
      patienceS !== undefined &&
      startedAt === undefined &&
      !this.overlap &&
      !line.isHeld() &&
      at - askedAt >= patienceS
    );
  }

  private quietMs(at: number): number {
    const { startedAt, speakingUntil } = this.reply;
    return startedAt === undefined ? 0 : (at - speakingUntil) * 1000;
  }

  private isOver(at: number, event: AgentEvent | undefined): boolean {
    if (this.overlap) return false;
    const { line } = this.options;
    const { startedAt, transcript, segments } = this.reply;
    const saidSomething =
      startedAt !== undefined || transcript !== undefined || segments.length;
    if (event?.turnComplete) {
      if (saidSomething) return true;
      // Unless it's the end of the reply that was cut off, arriving late.
      if (!this.last)
        this.deadline = Math.min(this.deadline, now() + EMPTY_TURN_GRACE_S);
    }
    return (
      !line.signalsTurnComplete() &&
      this.quietMs(at) >= line.endOfTurnSilenceMs &&
      !line.isHeld()
    );
  }

  private recordCutOff(): void {
    const { cutOff, turns, interrupter, inCall } = this.options;
    const { pcm, startedAt } = cutOff ?? {};
    if (!pcm || startedAt === undefined || secondsOf(pcm) < MIN_CUT_OFF_S)
      return;
    interrupter.replyBegan();
    const text = cutOff?.transcript ?? "";
    this.cutOff = new Turn({
      role: "assistant",
      content: text,
      audio: toAudio(pcm, inCall(startedAt)),
      latencyMs: 0,
      interrupted: true,
    });
    turns.push(this.cutOff);
    this.transcribeLater(this.cutOff, pcm, text, false);
  }

  /** Add what was heard of the reply to the conversation. */
  private record(end: { interrupted?: boolean; isUnfinished?: boolean }): void {
    const { reply } = this;
    const { line, turns, inCall } = this.options;
    const { startedAt, askedAt } = reply;
    const text = reply.transcript ?? reply.segments.join(" ");
    if (startedAt === undefined && !text) return;

    const pcm = startedAt !== undefined && {
      samples: concatSamples(reply.frames.slice(0, reply.voicedFrames)),
      sampleRate: line.sampleRate,
    };
    const latencyS =
      startedAt === undefined
        ? undefined
        : startedAt - askedAt - line.heldTimeBetween(askedAt, startedAt);
    const turn = new Turn({
      role: "assistant",
      content: text,
      audio: pcm ? toAudio(pcm, inCall(startedAt)) : undefined,
      latencyMs:
        latencyS === undefined ? undefined : Math.max(0, latencyS) * 1000,
      interrupted: end.interrupted || undefined,
      providerTranscript: reply.heard.join(" ") || undefined,
    });
    // Before anything the caller said over it.
    turns.splice(reply.index, 0, turn);
    this.last = turn;

    const isUnfinished = end.isUnfinished && line.signalsTurnComplete();
    // A transcript is of all the agent meant to say, which is more than was
    // heard of a reply that was cut off.
    if (pcm && (end.interrupted || isUnfinished || !text))
      this.transcribeLater(turn, pcm, text, isUnfinished ?? false);
  }

  private transcribeLater(
    ...args: Parameters<InterruptibleExchange["transcribeInto"]>
  ): void {
    const transcribing = this.transcribeInto(...args);
    // Thrown by `finish()`, which it can fail before.
    transcribing.catch(() => {});
    this.inBackground.push(transcribing);
  }

  private async transcribeInto(
    turn: Turn,
    pcm: Pcm,
    intended: string,
    isUnfinished: boolean,
  ): Promise<void> {
    const pad = silence(TRANSCRIPTION_PAD_S, pcm.sampleRate);
    const content = await this.options.transcribe({
      ...pcm,
      samples: concatSamples([pcm.samples, pad.samples]),
    });
    if (intended && intended !== content)
      turn.metadata = {
        intended_content: intended,
        ...(isUnfinished && { ended_without_agent_signal: true }),
      };
    turn.content = content;
  }
}
