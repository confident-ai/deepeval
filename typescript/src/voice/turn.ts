// Works out when the agent starts and stops talking, from the events a connector
// receives.

import { concatSamples, FRAME_MS, rms, type Pcm } from "@/voice/pcm";

/** Seconds, from a clock that never goes back. */
export const now = () => performance.now() / 1000;

/** Something a connector received from the agent. */
export interface AgentEvent {
  /** When it arrived, from {@link now}. */
  receivedAt: number;
  /** Mono samples at the connector's `receiveSampleRate`. */
  audio?: Int16Array;
  /** All the agent has said this turn, replacing any earlier transcript. */
  transcript?: string;
  /** The next part of what the agent said. */
  transcriptSegment?: string;
  /** What the last part came down to, once the agent was cut off in it. */
  transcriptCorrection?: string;
  /** What the agent heard the caller say. */
  providerTranscript?: string;
  turnComplete?: boolean;
  /** The agent stopped, and dropped what it had sent but not said yet. */
  interrupted?: boolean;
  callEnded?: boolean;
  /** The agent failed, which ends the simulation. */
  error?: Error;
}

/** Events in the order they came, for one reader at a time. */
export class AgentEventQueue {
  private events: AgentEvent[] = [];
  private waiting?: () => void;

  push(event: AgentEvent): void {
    this.events.push(event);
    this.waiting?.();
  }

  /** Put an event back, to be the next one taken. */
  putBack(event: AgentEvent): void {
    this.events.unshift(event);
  }

  /** Take everything that has arrived. */
  drain(): AgentEvent[] {
    return this.events.splice(0);
  }

  /** The next event, or `undefined` if none comes within `seconds`. */
  async take(seconds: number): Promise<AgentEvent | undefined> {
    if (this.events.length === 0 && seconds > 0) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(done, seconds * 1000);
        function done() {
          clearTimeout(timer);
          resolve();
        }
        this.waiting = done;
      });
      this.waiting = undefined;
    }
    return this.events.shift();
  }
}

export interface AgentSpeech {
  /** Without the silence around it. `undefined` when nothing was heard. */
  pcm?: Pcm;
  /** When it began, from {@link now}. */
  startedAt?: number;
  transcript?: string;
  providerTranscript?: string;
}

export interface ListenOptions {
  sampleRate: number;
  /** Anything quieter is silence. */
  silenceThresholdRms: number;
  /**
   * How long the agent has to be silent to have finished. `undefined` when it
   * says so itself, which makes silence only a pause.
   */
  endOfTurnSilenceMs?: number;
  /** How long to wait for the agent to begin. */
  startTimeoutS: number;
  /** How long to listen for in all. */
  maxTurnTimeoutS: number;
  /** How long a transcript can trail the audio it's of. */
  transcriptGraceS?: number;
  /** Whether the agent is silent because it's waiting on us. */
  isHeld?: () => boolean;
}

/** With no audio at all for this long, whatever was being said is over. */
const EXTRA_GAP_S = 0.5;
const MIN_GAP_S = 1;
/** How often to look again at whether the agent is held. */
const HOLD_POLL_S = 0.1;
/**
 * How long an agent that says it's done without having spoken gets to say
 * otherwise. It can be the end of its last turn, or of a tool call before it.
 */
export const EMPTY_TURN_GRACE_S = 5;

/** Hear the agent's turn out. */
export async function listen(
  queue: AgentEventQueue,
  options: ListenOptions,
): Promise<AgentSpeech> {
  const { sampleRate, silenceThresholdRms, endOfTurnSilenceMs } = options;
  const chunks: Int16Array[] = [];
  /** How many of `chunks` there are up to the last sound. */
  let voicedChunks = 0;
  let startedAt: number | undefined;
  let silentMs = 0;
  let transcript: string | undefined;
  const segments: string[] = [];
  const heard: string[] = [];

  const readText = (event: AgentEvent) => {
    if (event.transcript) transcript = event.transcript;
    if (event.transcriptSegment) segments.push(event.transcriptSegment);
    if (event.transcriptCorrection && segments.length > 0)
      segments[segments.length - 1] = event.transcriptCorrection;
    if (event.providerTranscript) heard.push(event.providerTranscript);
  };
  const isVoiced = (audio: Int16Array) => rms(audio) >= silenceThresholdRms;
  const hasTranscript = () => transcript !== undefined || segments.length > 0;

  const gapS =
    endOfTurnSilenceMs === undefined
      ? Infinity
      : Math.max(MIN_GAP_S, endOfTurnSilenceMs / 1000 + EXTRA_GAP_S);
  let startDeadline = now() + options.startTimeoutS;
  let deadline =
    now() + Math.max(options.maxTurnTimeoutS, options.startTimeoutS);
  let lastEventAt = now();

  for (;;) {
    const before = now();
    const limit =
      startedAt === undefined
        ? Math.min(startDeadline, deadline)
        : Math.min(deadline, lastEventAt + gapS);
    const isHeld = options.isHeld?.() ?? false;
    const event = await queue.take(
      isHeld ? HOLD_POLL_S : Math.max(0, limit - before),
    );
    if (isHeld) {
      // Waiting on us isn't the agent's own silence, so none of it counts.
      const waited = now() - before;
      startDeadline += waited;
      deadline += waited;
      lastEventAt += waited;
      silentMs = 0;
    }
    if (!event) {
      if (!isHeld && !options.isHeld?.()) break;
      // It can have begun waiting on us partway through this wait. Once that's
      // over, it gets as long as ever to go on.
      lastEventAt = now();
      startDeadline = Math.max(startDeadline, lastEventAt + MIN_GAP_S);
      deadline = Math.max(deadline, lastEventAt + MIN_GAP_S);
      continue;
    }

    readText(event);
    if (event.audio) {
      lastEventAt = now();
      const voiced = isVoiced(event.audio);
      if (voiced) startedAt ??= event.receivedAt;
      if (startedAt !== undefined) {
        chunks.push(event.audio);
        if (voiced) {
          voicedChunks = chunks.length;
          silentMs = 0;
        } else {
          silentMs += (event.audio.length / sampleRate) * 1000;
        }
      }
    }
    if (event.callEnded) break;
    if (event.turnComplete) {
      if (startedAt !== undefined || hasTranscript()) break;
      startDeadline = Math.min(startDeadline, now() + EMPTY_TURN_GRACE_S);
    }
    if (
      endOfTurnSilenceMs !== undefined &&
      silentMs >= endOfTurnSilenceMs &&
      !options.isHeld?.()
    )
      break;
  }

  // Text comes separately from the audio, and can be just behind it.
  if (startedAt !== undefined && !hasTranscript()) {
    const until = now() + (options.transcriptGraceS ?? 0);
    while (!hasTranscript() && now() < until) {
      const event = await queue.take(until - now());
      if (!event) break;
      if (event.callEnded || (event.audio && isVoiced(event.audio))) {
        // The start of something else.
        queue.putBack(event);
        break;
      }
      readText(event);
    }
  }

  return {
    pcm:
      startedAt === undefined
        ? undefined
        : {
            samples: concatSamples(chunks.slice(0, voicedChunks)),
            sampleRate,
          },
    startedAt,
    transcript: transcript ?? (segments.join(" ") || undefined),
    providerTranscript: heard.join(" ") || undefined,
  };
}

/**
 * What of the events that arrived while the caller was talking belongs to the
 * agent's reply. The rest is left over from before it.
 */
export function replyEvents(
  events: AgentEvent[],
  speechEndedAt: number,
  silenceThresholdRms: number,
): AgentEvent[] {
  // It can begin before the caller has finished, by talking over them.
  const firstVoiced = events.findIndex(
    ({ audio }) => audio && rms(audio) >= silenceThresholdRms,
  );
  return events.filter(
    (event, index) =>
      event.callEnded ||
      event.providerTranscript ||
      event.receivedAt >= speechEndedAt ||
      (firstVoiced >= 0 && index >= firstVoiced),
  );
}

/**
 * How many of the events belong to something the agent said, and finished
 * saying, while the caller was still talking. It gave way, so its reply is
 * still to come.
 */
export function countCutOff(
  events: AgentEvent[],
  speechEndedAt: number,
  options: Pick<
    ListenOptions,
    "sampleRate" | "silenceThresholdRms" | "endOfTurnSilenceMs"
  >,
): number {
  const { sampleRate, silenceThresholdRms } = options;
  const endOfTurnSilenceMs = options.endOfTurnSilenceMs ?? Infinity;
  let count = 0;
  let isTalking = false;
  let silentMs = 0;
  for (const [index, { receivedAt, audio, turnComplete }] of events.entries()) {
    if (receivedAt >= speechEndedAt) break;
    if (audio && rms(audio) >= silenceThresholdRms) {
      isTalking = true;
      silentMs = 0;
    } else if (audio) {
      silentMs += (audio.length / sampleRate) * 1000;
    }
    if (isTalking && (turnComplete || silentMs >= endOfTurnSilenceMs)) {
      count = index + 1;
      isTalking = false;
    }
  }
  return count;
}

/** Sends frames at the speed they'd be spoken, as a real line would. */
export class RealTimePacer {
  private startedAt?: number;
  private sent = 0;

  async next(): Promise<void> {
    this.startedAt ??= now();
    const due = this.startedAt + (this.sent * FRAME_MS) / 1000;
    this.sent++;
    const ahead = due - now();
    if (ahead > 0) await sleep(ahead);
  }
}

export const sleep = (seconds: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, seconds * 1000));

/** `eager` for agents that answer in one breath, `patient` for ones that pause. */
export type TurnDetection = "eager" | "balanced" | "patient";

const TURN_DETECTION = {
  eager: { endOfTurnSilenceMs: 500, maxTurnTimeoutS: 20 },
  balanced: { endOfTurnSilenceMs: 800, maxTurnTimeoutS: 30 },
  patient: { endOfTurnSilenceMs: 2500, maxTurnTimeoutS: 120 },
};

export function turnDetectionTiming(level: TurnDetection = "balanced") {
  const timing = TURN_DETECTION[level];
  if (!timing)
    throw new Error(
      `Unknown 'turnDetection' ${JSON.stringify(level)}. Use "eager", "balanced" or "patient".`,
    );
  return timing;
}
