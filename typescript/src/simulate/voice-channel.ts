import * as path from "node:path";
import type { ConversationalGolden } from "@/dataset/golden";
import type { Persona } from "@/dataset/persona";
import { DeepEvalError } from "@/errors";
import { getLogger } from "@/logger";
import type { AgentChannel } from "@/simulate/channel";
import { type ConversationalTestCase, Turn } from "@/test-case";
import { Audio } from "@/test-case/audio";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";
import { withBackground } from "@/voice/background";
import type { VoiceConfig } from "@/voice/config";
import type { BaseVoiceConnector } from "@/voice/connectors/base";
import {
  hearInterruptibly,
  Interrupter,
  type Interjection,
} from "@/voice/interruption";
import type { VoiceLine } from "@/voice/line";
import {
  createRunFolder,
  safeFolderName,
  saveConversationAudio,
} from "@/voice/output";
import { hasSound, readPcm, silence, toAudio, type Pcm } from "@/voice/pcm";
import { renderCall } from "@/voice/timeline";
import { now, type AgentSpeech } from "@/voice/turn";

const logger = getLogger("deepeval.simulator.voice");

const GREETING_TIMEOUT_S = 15;
/** Sent when the caller says nothing, to a connector that can't just listen. */
const SILENCE_S = 1;
/** An agent that keeps talking is interrupted by what the caller has to say. */
const MAX_ABSORBED = 5;

/** The calls of one `simulate()`. */
export class VoiceRun {
  /** In USD. Speech whose price isn't known is left out. */
  ttsCost = 0;
  sttCost = 0;
  private folder?: string;
  private readonly folders = new Set<string>();

  constructor(
    readonly config: VoiceConfig,
    private readonly numGoldens: number,
  ) {}

  /** `null` when recordings aren't saved. */
  folderFor(golden: ConversationalGolden, index: number): string | null {
    const { outputDir } = this.config;
    if (outputDir === null) return null;
    this.folder ??= createRunFolder(outputDir);
    if (this.numGoldens <= 1) return this.folder;
    let name = golden.name
      ? safeFolderName(golden.name)
      : `conversation-${index}`;
    // Goldens can share a name, and would then overwrite each other. Some file
    // systems don't tell cases apart.
    while (this.folders.has(name.toLowerCase())) name = `${name}-${index}`;
    this.folders.add(name.toLowerCase());
    return path.join(this.folder, name);
  }
}

/** Reaches the agent over a call, by speaking to it. */
export class VoiceChannel implements AgentChannel {
  readonly isLive = true;
  private readonly connector: BaseVoiceConnector;
  private readonly persona?: Persona;
  private connectedAt = 0;
  private readonly interrupter?: Interrupter;
  private line?: VoiceLine;
  /** The golden's own turns, whose audio isn't from this call. */
  private readonly earlier: WeakSet<Turn>;
  private readonly unused: Promise<unknown>[] = [];

  constructor(
    private readonly run: VoiceRun,
    golden: ConversationalGolden,
    /** Write what the caller cuts in with, from the conversation so far. */
    private readonly writeInterruption: (
      turns: Turn[],
      isFrustrated: boolean,
    ) => Promise<string>,
  ) {
    this.connector = run.config.makeConnector();
    this.persona = golden.persona;
    this.earlier = new WeakSet(golden.turns);
    const behavior = this.persona?.interruptionBehavior;
    if (behavior && !this.persona?.muted)
      this.interrupter = new Interrupter(behavior);
  }

  get hasEnded(): boolean {
    return this.connector.callEnded;
  }

  get endReason(): string | undefined {
    return this.connector.endReason;
  }

  async open(): Promise<void> {
    await this.connector.connect();
    this.connectedAt = now();
    if (!this.interrupter) return;
    this.line = this.connector.openLine();
    if (!this.line)
      throw new DeepEvalError(
        `A persona with an 'interruptionBehavior' can't talk over an agent through ${this.connector.constructor.name}. Extend BaseWebSocketConnector, or use one of the built-in connectors.`,
      );
  }

  async close(): Promise<void> {
    try {
      await this.connector.disconnect();
    } catch (error) {
      // Must not hide why the call ended, if that was an error.
      logger.warning(`Couldn't hang up cleanly: ${error}`);
    }
    await Promise.allSettled(this.unused);
  }

  async listenForGreeting(turns: Turn[]): Promise<void> {
    if (this.connector.canListen) {
      const speech = await this.connector.hear(
        this.persona?.holdTimeout ?? GREETING_TIMEOUT_S,
      );
      if (speech) await this.addAgentSpeech(turns, turns.length, speech);
      return;
    }
    const greeting = await this.say(await this.silence());
    if (greeting.content || greeting.audio) turns.push(greeting);
  }

  async catchUp(turns: Turn[]): Promise<boolean> {
    return this.absorb(turns, turns.length);
  }

  async exchange(turns: Turn[], patienceS?: number): Promise<Turn> {
    this.connector.patienceS = patienceS;
    const { content, audio: said, metadata } = turns[turns.length - 1];
    // The agent talked through an interruption, so the caller says it again.
    if (metadata?.barge_in && said)
      turns.push(new Turn({ role: "user", content }));
    // A golden's own last turn isn't spoken by a muted caller either.
    const text = this.persona?.muted ? "" : turns[turns.length - 1].content;
    const interjection = this.interrupter?.cutsInNext
      ? this.prepareInterjection([...turns])
      : undefined;
    // Awaited once it's needed, which a failure before then would beat it to.
    interjection?.catch(() => {});
    if (interjection) this.unused.push(interjection);
    const audio = text.trim()
      ? await this.synthesize(text)
      : await this.silence();
    // Speaking takes time to prepare, and the agent may have filled it.
    for (let i = 0; i < MAX_ABSORBED; i++)
      if (!(await this.absorb(turns, turns.length - 1))) break;
    // Replaced rather than changed, since it can be one of the golden's turns.
    const last = turns.length - 1;
    turns[last] = new Turn({ ...turns[last], audio });
    if (this.line && this.interrupter)
      return this.sayInterruptibly(
        this.line,
        this.interrupter,
        turns,
        audio,
        interjection,
      );
    const reply = await this.say(audio, turns[last]);
    if (!this.hasEnded || reply.content || reply.audio) turns.push(reply);
    return reply;
  }

  private async sayInterruptibly(
    line: VoiceLine,
    interrupter: Interrupter,
    turns: Turn[],
    audio: Audio,
    interjection: Promise<Interjection | undefined> | undefined,
  ): Promise<Turn> {
    const userTurn = turns[turns.length - 1];
    if (this.hasEnded) {
      userTurn.audio = undefined;
      return new Turn({ role: "assistant", content: "" });
    }
    const { startedAt, speechEndedAt, cutOff } = await line.say(
      await readPcm(audio),
    );
    audio.startTime = this.inCall(startedAt);
    await this.keepSpoken(userTurn, speechEndedAt - startedAt);
    const reply = await hearInterruptibly({
      line,
      interrupter,
      turns,
      askedAt: speechEndedAt,
      cutOff,
      interjection,
      patienceS: this.connector.patienceS,
      transcribe: (pcm) => this.transcribe(toAudio(pcm)),
      inCall: (at) => this.inCall(at),
    });
    if (reply) return reply;
    const empty = new Turn({ role: "assistant", content: "" });
    if (!this.hasEnded) {
      this.warnSilent();
      turns.push(empty);
    }
    return empty;
  }

  private async prepareInterjection(
    turns: Turn[],
  ): Promise<Interjection | undefined> {
    const content = (
      await this.writeInterruption(
        turns,
        this.interrupter?.isFrustrated ?? false,
      )
    ).trim();
    if (!content) return undefined;
    return { content, pcm: await readPcm(await this.synthesize(content)) };
  }

  private warnSilent(): void {
    logger.warning(
      "The agent didn't say anything. Check that it's running, and that it uses the audio format its connector expects.",
    );
  }

  async finish(
    testCase: ConversationalTestCase,
    golden: ConversationalGolden,
    index: number,
  ): Promise<void> {
    testCase.voice = true;
    const turns = testCase.turns.filter((turn) => !this.earlier.has(turn));
    if (this.run.config.recordCall) {
      try {
        const recording = await renderCall(turns, "stereo");
        if (recording)
          testCase.audio = Audio.fromBytes(recording, {
            mimeType: "audio/wav",
          });
      } catch (error) {
        logger.warning(`Couldn't make a recording of the call: ${error}`);
      }
    }
    const folder = this.run.folderFor(golden, index);
    if (folder)
      await saveConversationAudio(
        testCase,
        folder,
        this.run.config.combineAudioFiles ? turns : undefined,
      );
  }

  /** Drop what the caller never got to say, as the call ended. */
  private async keepSpoken(turn: Turn, seconds: number): Promise<void> {
    if (!this.hasEnded || !turn.audio) return;
    const pcm = await readPcm(turn.audio);
    const samples = pcm.samples.slice(
      0,
      Math.max(0, Math.ceil(seconds * pcm.sampleRate)),
    );
    if (samples.length === pcm.samples.length) return;
    turn.audio =
      samples.length > 0
        ? toAudio({ ...pcm, samples }, turn.audio.startTime)
        : undefined;
  }

  /** Say `audio` to the agent, and return its reply as a turn. */
  private async say(audio: Audio, userTurn?: Turn): Promise<Turn> {
    const before = now();
    const reply = await this.connector.exchangeTurn(audio);
    const { inputStartedAt = before, inputEndedAt } = reply;
    audio.startTime = this.inCall(inputStartedAt);
    if (userTurn && inputEndedAt !== undefined)
      await this.keepSpoken(userTurn, inputEndedAt - inputStartedAt);

    const spoken = reply.audio && (await readPcm(reply.audio));
    const hasSpeech = spoken
      ? hasSound(spoken, this.connector.silenceThresholdRms)
      : false;
    if (!hasSpeech && !reply.transcript) {
      if (!this.hasEnded) this.warnSilent();
      return new Turn({
        role: "assistant",
        content: "",
        providerTranscript: reply.providerTranscript,
      });
    }
    // A copy, as an agent in this process can return the same one every time.
    const replyAudio =
      spoken &&
      toAudio(
        spoken,
        this.inCall(
          reply.audioStartedAt ??
            before + (audio.duration ?? 0) + (reply.latencyMs ?? 0) / 1000,
        ),
      );
    return new Turn({
      role: "assistant",
      // Silence isn't transcribed: models hear words in it.
      content: reply.transcript || (await this.transcribe(replyAudio as Audio)),
      audio: replyAudio,
      latencyMs: reply.latencyMs,
      providerTranscript: reply.providerTranscript,
    });
  }

  /** Add what the agent has said unprompted to `turns`, before `at`. */
  private async absorb(turns: Turn[], at: number): Promise<boolean> {
    if (!this.connector.canListen) return false;
    const speech = await this.connector.hear(0);
    if (!speech) return false;
    await this.addAgentSpeech(turns, at, speech);
    return true;
  }

  private async addAgentSpeech(
    turns: Turn[],
    at: number,
    speech: AgentSpeech,
  ): Promise<void> {
    const audio =
      speech.pcm && toAudio(speech.pcm, this.inCall(speech.startedAt ?? now()));
    const content =
      speech.transcript || (audio ? await this.transcribe(audio) : "");
    const previous = turns[at - 1];
    // Nobody spoke in between, so it's the same turn after a pause.
    if (previous?.role === "assistant")
      turns[at - 1] = await continueTurn(
        // The golden's own audio isn't from this call.
        this.earlier.has(previous)
          ? new Turn({ ...previous, audio: undefined })
          : previous,
        content,
        audio,
      );
    else {
      this.interrupter?.replyBegan();
      turns.splice(at, 0, new Turn({ role: "assistant", content, audio }));
    }
  }

  private async silence(): Promise<Audio> {
    return this.withBackground(silence(SILENCE_S, this.connector.sampleRate));
  }

  private async withBackground(speech: Pcm): Promise<Audio> {
    return toAudio(await withBackground(speech, this.persona?.backgroundNoise));
  }

  private async synthesize(text: string): Promise<Audio> {
    const { audio, cost } = await withoutAutomaticTracing(() =>
      this.run.config.ttsModel.synthesize(text, { voice: this.persona?.voice }),
    );
    this.run.ttsCost += cost ?? 0;
    // Written again, as a streamed WAV doesn't give its real length.
    return this.withBackground(await readPcm(audio));
  }

  private async transcribe(audio: Audio): Promise<string> {
    const { text, cost } = await withoutAutomaticTracing(() =>
      this.run.config.sttModel.transcribe(
        audio,
        this.persona?.multilingualStt ? { language: "auto" } : {},
      ),
    );
    this.run.sttCost += cost ?? 0;
    return text;
  }

  /** Seconds since the call connected. */
  private inCall(at: number): number {
    return Math.max(0, at - this.connectedAt);
  }
}

async function continueTurn(
  turn: Turn,
  content: string,
  audio: Audio | undefined,
): Promise<Turn> {
  const more = new Turn({ role: "assistant", content, audio });
  const parts = [turn, more].filter((part) => part.audio);
  const joined = await renderCall(parts, "mono");
  return new Turn({
    ...turn,
    content: [turn.content.trim(), content.trim()].filter(Boolean).join(" "),
    audio:
      joined &&
      toAudio(
        await readPcm(Audio.fromBytes(joined, { mimeType: "audio/wav" })),
        parts[0].audio?.startTime,
      ),
  });
}
