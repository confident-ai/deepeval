import { randomUUID } from "node:crypto";
import * as cliProgress from "cli-progress";
import { z, type ZodType } from "zod";
import type { ConversationalGolden } from "@/dataset/golden";
import { parseTurns } from "@/dataset/utils";
import { mapWithConcurrency } from "@/env-flags";
import { SimulationStream } from "@/evaluate/test-run/stream";
import { getLogger } from "@/logger";
import { initializeModel } from "@/metrics/utils";
import type { DeepEvalBaseLLM } from "@/models";
import { parseModelOutput } from "@/models/utils";
import {
  CallbackChannel,
  type AgentChannel,
  type ModelCallback,
} from "@/simulate/channel";
import {
  defaultSimulationNode,
  GraphPosition,
  resolveTemplate,
  SimulationNode,
  toUserTurn,
} from "@/simulate/graph";
import { PlatformUser } from "@/simulate/platform";
import type { StoppingContext, StoppingController } from "@/simulate/stopping";
import {
  checkExpectedOutcomePrompt,
  classifyEdgePrompt,
  interruptionPrompt,
} from "@/simulate/template";
import { VoiceChannel, VoiceRun } from "@/simulate/voice-channel";
import { captureConversationSimulatorRun } from "@/telemetry";
import { ConversationalTestCase, Turn } from "@/test-case";
import { turnTexts } from "@/test-case/conversational-test-case";
import { checkIfMultimodal } from "@/test-case/mllm-image";
import { withoutAutomaticTracing } from "@/tracing/otel/setup";
import { isConfident } from "@/utils";
import { VoiceConfig } from "@/voice/config";

const logger = getLogger("deepeval.simulator");

const AGENT_REQUIRED_MESSAGE =
  "Pass either 'modelCallback', for an agent people write to, or 'voiceConfig', for one they speak to.";

const DEFAULT_MAX_CONCURRENT = 5;
const DEFAULT_MAX_USER_SIMULATIONS = 10;
/** An agent that never stops talking can't keep the user from replying. */
const MAX_CATCH_UPS = 3;

const interruptionSchema = z.object({ utterance: z.string() });
const simulatedInputSchema = z.object({ simulated_input: z.string() });
const completionSchema = z.object({
  is_complete: z.boolean(),
  reason: z.string(),
});
const edgeChoiceSchema = z.object({
  index: z.number().nullish(),
  reason: z.string().nullish(),
});

interface SharedOptions {
  /**
   * The model that plays the user. When it's left out and you're logged in,
   * Confident AI plays the user, unless another option here needs a model.
   */
  simulatorModel?: DeepEvalBaseLLM | string;
  /** The language the user speaks. Defaults to English. */
  language?: string;
  /** The most conversations simulated at once. Defaults to 5. */
  maxConcurrent?: number;
  /**
   * Decides when to stop, in place of the golden's `expectedOutcome` being met.
   */
  stoppingController?: StoppingController;
  /** The root of a graph of what the user says, and when. */
  simulationGraph?: SimulationNode;
}

export type ConversationSimulatorOptions = SharedOptions &
  (
    | {
        /** Your agent, as a function. */
        modelCallback: ModelCallback;
        voiceConfig?: undefined;
      }
    | {
        /** How to call your agent, when people speak to it. */
        voiceConfig: VoiceConfig;
        modelCallback?: undefined;
      }
    | {
        /** Without either, only `nextTurn()` can be used. */
        modelCallback?: undefined;
        voiceConfig?: undefined;
      }
  );

export interface SimulateOptions {
  conversationalGoldens: ConversationalGolden[];
  /** The most turns the user takes in a conversation. Defaults to 10. */
  maxUserSimulations?: number;
  showProgress?: boolean;
  /** The project whose Confident AI usage to simulate with. */
  projectId?: string;
  /**
   * Show the conversations on Confident AI as they happen, when you're logged in,
   * in a test run that evaluating them finishes. Defaults to true.
   */
  stream?: boolean;
  /** Called after every turn, with the conversation so far. */
  onTurn?: (turns: Turn[], index: number) => unknown;
  /** Called as each conversation finishes. */
  onSimulationComplete?: (
    testCase: ConversationalTestCase,
    index: number,
  ) => unknown;
}

/**
 * Where a conversation driven by `nextTurn()` is. It's plain JSON, so it can be
 * sent to another process and back between turns. Pass the one a step returned to
 * the next call as it is.
 *
 * `node` and the keys of `nodeVisits` are positions in the simulation graph, so
 * every call for one conversation needs a graph built the same way.
 */
export interface SimulationState {
  threadId: string;
  simulatedUserTurns: number;
  node: number;
  nodeVisits: Record<number, number>;
  endsAfterReply: boolean;
}

/** One step of a conversation that you drive. */
export interface SimulationStep {
  /** Ends with the user's message to reply to, unless `completed` is true. */
  turns: Turn[];
  state: SimulationState;
  completed: boolean;
  /** Whether the last turn is the user's. */
  awaitingReply: boolean;
}

export interface NextTurnOptions {
  golden: ConversationalGolden;
  /**
   * The conversation so far, which can have been through JSON. Defaults to the
   * golden's turns.
   */
  turns?: (Turn | ConstructorParameters<typeof Turn>[0])[];
  /** The state the previous step returned. Leave it out to start. */
  state?: SimulationState;
  /** The most turns the user takes in the conversation. Defaults to 10. */
  maxUserSimulations?: number;
  /** The project whose Confident AI usage to simulate with. */
  projectId?: string;
}

/** One `simulate()` call. */
interface Run {
  maxUserSimulations: number;
  onTurn?: SimulateOptions["onTurn"];
  onSimulationComplete?: SimulateOptions["onSimulationComplete"];
  /** Set when Confident AI plays the user. */
  platform?: PlatformUser;
  voice?: VoiceRun;
  stream?: SimulationStream;
  onUserTurn: (index: number, simulated: number) => void;
}

interface Emission {
  turn: Turn;
  terminal: boolean;
}

export class ConversationSimulator {
  /**
   * What the simulator model cost in the last run, in USD, when known.
   * `nextTurn()` adds to it.
   */
  simulationCost?: number = 0;
  /** What the last run's speech cost in USD, as far as it's known. */
  ttsCost = 0;
  sttCost = 0;

  private readonly options: ConversationSimulatorOptions;
  private readonly graph: SimulationNode;
  private readonly language: string;
  private readonly maxConcurrent: number;
  private model?: DeepEvalBaseLLM;

  constructor(options: ConversationSimulatorOptions = {}) {
    const { modelCallback, voiceConfig } = options;
    if (modelCallback !== undefined && voiceConfig !== undefined)
      throw new TypeError(AGENT_REQUIRED_MESSAGE);
    if (modelCallback !== undefined && typeof modelCallback !== "function")
      throw new TypeError("'modelCallback' must be a function.");
    if (voiceConfig !== undefined && !(voiceConfig instanceof VoiceConfig))
      throw new TypeError(
        "'voiceConfig' must be a VoiceConfig: `new VoiceConfig({ connector })`.",
      );
    const { simulationGraph } = options;
    if (
      simulationGraph !== undefined &&
      !(simulationGraph instanceof SimulationNode)
    )
      throw new TypeError("'simulationGraph' must be a SimulationNode.");
    this.maxConcurrent = options.maxConcurrent ?? DEFAULT_MAX_CONCURRENT;
    if (!(this.maxConcurrent >= 1))
      throw new Error("'maxConcurrent' must be at least 1.");
    this.options = options;
    this.graph = simulationGraph ?? defaultSimulationNode();
    this.language = options.language ?? "English";
  }

  async simulate(args: SimulateOptions): Promise<ConversationalTestCase[]> {
    if (!this.options.modelCallback && !this.options.voiceConfig)
      throw new TypeError(AGENT_REQUIRED_MESSAGE);
    const goldens = args.conversationalGoldens;
    const maxUserSimulations = resolveMaxUserSimulations(args);

    this.assertReadsImages(goldens);
    captureConversationSimulatorRun(goldens.length);
    this.simulationCost = 0;
    const platform = this.usesPlatform()
      ? new PlatformUser(args.projectId)
      : undefined;
    if (!platform) this.simulatorModel();
    const { voiceConfig } = this.options;
    voiceConfig?.assertParallelCalls(
      Math.min(this.maxConcurrent, goldens.length),
    );
    const voice = voiceConfig && new VoiceRun(voiceConfig, goldens.length);

    const bars =
      args.showProgress !== false && goldens.length > 0
        ? new cliProgress.MultiBar(
            {
              clearOnComplete: true,
              hideCursor: true,
              format: "{label} {bar} | {percentage}%",
            },
            cliProgress.Presets.shades_classic,
          )
        : undefined;
    const overall = bars?.create(goldens.length, 0, {
      label: "Simulating conversations:",
    });
    const conversationBars = new Map<number, cliProgress.SingleBar>();
    const run: Run = {
      maxUserSimulations,
      onTurn: args.onTurn,
      onSimulationComplete: args.onSimulationComplete,
      platform,
      voice,
      onUserTurn: (index, simulated) =>
        conversationBars.get(index)?.update(simulated),
    };

    const streaming =
      args.stream !== false && goldens.length > 0
        ? SimulationStream.open()
        : undefined;
    run.stream = streaming?.stream;

    let conversations: ConversationalTestCase[];
    try {
      conversations = await mapWithConcurrency(
        goldens,
        this.maxConcurrent,
        async (golden, index) => {
          const bar = bars?.create(maxUserSimulations, 0, {
            label: `  Simulating conversation #${index + 1}:`,
          });
          if (bar) conversationBars.set(index, bar);
          try {
            return await this.simulateConversation(golden, index, run);
          } finally {
            if (bar) bars?.remove(bar);
            overall?.increment();
          }
        },
      );
    } catch (error) {
      // One that was open before has other conversations in it.
      if (streaming?.isNew) await streaming.stream.stop("failed");
      throw error;
    } finally {
      bars?.stop();
      this.ttsCost = voice?.ttsCost ?? 0;
      this.sttCost = voice?.sttCost ?? 0;
    }
    console.log(
      `\u2705 Successfully simulated ${goldens.length} conversations`,
    );
    return conversations;
  }

  /**
   * Simulate one user turn, for an agent the simulator can't call.
   *
   * `simulate()` calls your agent through `modelCallback`. When it can only be
   * reached from another process, such as a CI job, drive the conversation
   * yourself instead: reply to the last turn of the step this returns, add the
   * reply to its turns, and pass them back with its state until it's completed.
   * The conversation follows the same graph, stopping logic and turn limit as
   * `simulate()`. Text only.
   */
  async nextTurn(args: NextTurnOptions): Promise<SimulationStep> {
    const { golden, state: previous } = args;
    if (this.options.voiceConfig)
      throw new TypeError(
        "'nextTurn' simulates text conversations. Use 'simulate' with a 'voiceConfig'.",
      );
    const maxUserSimulations = resolveMaxUserSimulations(args);

    this.assertReadsImages([golden]);
    const turns = parseTurns(args.turns ?? golden.turns ?? []);
    const state: SimulationState = previous
      ? { ...previous, nodeVisits: { ...previous.nodeVisits } }
      : {
          threadId: randomUUID(),
          simulatedUserTurns: 0,
          node: 0,
          nodeVisits: {},
          endsAfterReply: false,
        };
    const awaitsReply = () => turns.at(-1)?.role === "user";
    const step = (completed: boolean): SimulationStep => ({
      turns,
      state,
      completed,
      awaitingReply: awaitsReply(),
    });

    // A retry of a step that hasn't been replied to.
    if (previous && awaitsReply()) return step(false);
    if (state.endsAfterReply || state.simulatedUserTurns >= maxUserSimulations)
      return step(true);

    const run = {
      platform: this.usesPlatform()
        ? new PlatformUser(args.projectId)
        : undefined,
    };
    const position = GraphPosition.restore(this.graph, state);
    const reply = turns.at(-1);
    if (previous && reply) await this.followGraph(position, reply.content);
    const shouldStop = await this.shouldStop(run, {
      turns,
      golden,
      index: 0,
      threadId: state.threadId,
      simulatedUserTurns: state.simulatedUserTurns,
      maxUserSimulations,
      ...lastTurns(turns),
    });
    if (!shouldStop && !awaitsReply()) {
      const emission = await this.nextUserTurn(
        position,
        golden,
        turns,
        state.threadId,
        run,
      );
      if (emission) {
        position.recordVisit();
        turns.push(emission.turn);
        state.simulatedUserTurns++;
        state.endsAfterReply = emission.terminal;
      }
    }
    Object.assign(state, position.save());
    return step(shouldStop || !awaitsReply());
  }

  // ==========================================
  // One conversation
  // ==========================================

  private async simulateConversation(
    golden: ConversationalGolden,
    index: number,
    run: Run,
  ): Promise<ConversationalTestCase> {
    const threadId = randomUUID();
    const turns: Turn[] = [...(golden.turns ?? [])];
    const channel = this.openChannel(golden, threadId, run);
    const streamUuid = run.stream?.conversationStarted(golden, index);
    const metadata: Record<string, any> = { ...golden.additionalMetadata };
    if (golden.persona) metadata.Persona = golden.persona.characteristics;

    try {
      await channel.open();
      await this.converse({
        golden,
        index,
        run,
        threadId,
        turns,
        channel,
        metadata,
        streamUuid,
      });
    } finally {
      await channel.close();
    }

    const testCase = new ConversationalTestCase({
      turns,
      scenario: golden.scenario,
      userDescription: golden.userDescription,
      expectations: golden.expectations,
      expectedOutcome: golden.expectedOutcome,
      expectedTools: golden.expectedTools,
      context: golden.context,
      name: golden.name,
      metadata: Object.keys(metadata).length > 0 ? metadata : undefined,
      comments: golden.comments,
      tags: golden.tags,
      expectedLabels: golden.expectedLabels,
      _datasetRank: golden._datasetRank,
      _datasetAlias: golden._datasetAlias,
      _datasetId: golden._datasetId,
      _datasetVersion: golden._datasetVersion,
    });
    testCase._streamUuid = streamUuid;
    await channel.finish(testCase, golden, index);
    await run.onSimulationComplete?.(testCase, index);
    return testCase;
  }

  private async converse(conversation: {
    golden: ConversationalGolden;
    index: number;
    run: Run;
    threadId: string;
    turns: Turn[];
    channel: AgentChannel;
    metadata: Record<string, any>;
    streamUuid?: string;
  }): Promise<void> {
    const { golden, index, run, threadId, turns, channel, metadata } =
      conversation;
    const { persona } = golden;
    const position = new GraphPosition(this.graph);
    const muted = channel.isLive && (persona?.muted ?? false);
    const holdTimeout = channel.isLive ? persona?.holdTimeout : undefined;
    let simulated = 0;
    let catchUps = 0;
    let silentSeconds = 0;

    const hasEnded = () => {
      if (!channel.hasEnded) return false;
      metadata["Stop reason"] = "The agent ended the call";
      return true;
    };
    const turnAdded = () => {
      if (conversation.streamUuid)
        run.stream?.turnAdded(conversation.streamUuid, turns);
      return this.notifyTurn(run, turns, index);
    };
    const write = () =>
      this.nextUserTurn(position, golden, turns, threadId, run);

    if (channel.isLive && persona && !persona.speaksFirst) {
      const before = turns.length;
      await channel.listenForGreeting(turns);
      if (turns.length > before) await turnAdded();
    }

    while (simulated < run.maxUserSimulations && !hasEnded()) {
      const userIsNext = turns[turns.length - 1]?.role !== "user";
      // The agent hears a live caller think. Neither this nor the check below
      // needs the other's result, so they run together, and the turn is dropped
      // if the check says to stop.
      const ahead =
        channel.isLive && userIsNext && !muted ? write() : undefined;
      // Awaited below. This only keeps a failure from being reported as unhandled
      // while the check is still running, or after it has stopped the call.
      ahead?.catch(() => {});

      if (
        await this.shouldStop(run, {
          turns,
          golden,
          index,
          threadId,
          simulatedUserTurns: simulated,
          maxUserSimulations: run.maxUserSimulations,
          ...lastTurns(turns),
        })
      )
        return;

      let terminal = false;
      if (userIsNext && muted) {
        // An empty turn, so the transcript shows the silence.
        turns.push(new Turn({ role: "user", content: "" }));
      } else if (userIsNext) {
        const emission = await (ahead ?? write());
        if (hasEnded()) return;
        if (catchUps < MAX_CATCH_UPS && (await channel.catchUp(turns))) {
          // The agent went on talking, so what was written replies to only part
          // of what it said.
          catchUps++;
          await turnAdded();
          continue;
        }
        if (!emission) return;
        catchUps = 0;
        position.recordVisit();
        terminal = emission.terminal;
        turns.push(emission.turn);
      }
      if (userIsNext) {
        simulated++;
        run.onUserTurn(index, simulated);
        await turnAdded();
      }

      const startedAt = performance.now();
      const before = turns.length;
      const userTurns = countUserTurns(turns);
      const reply = await channel.exchange(turns);
      const interruptions = countUserTurns(turns) - userTurns;
      if (interruptions > 0) {
        simulated += interruptions;
        run.onUserTurn(index, Math.min(simulated, run.maxUserSimulations));
      }
      if (turns.length > before) await turnAdded();
      if (hasEnded()) return;

      if (holdTimeout !== undefined) {
        silentSeconds = reply.content.trim()
          ? 0
          : silentSeconds + (performance.now() - startedAt) / 1000;
        if (silentSeconds >= holdTimeout) {
          metadata["Stop reason"] = "The caller hung up on silence";
          return;
        }
      }
      if (terminal) return;
      if (simulated < run.maxUserSimulations)
        await this.followGraph(position, reply.content);
    }
  }

  private openChannel(
    golden: ConversationalGolden,
    threadId: string,
    run: Run,
  ): AgentChannel {
    return run.voice
      ? new VoiceChannel(run.voice, golden, async (turns, isFrustrated) => {
          const { utterance } = await this.generate(
            interruptionPrompt(golden, turns, this.language, isFrustrated),
            interruptionSchema,
          );
          return utterance;
        })
      : new CallbackChannel(
          this.options.modelCallback as ModelCallback,
          threadId,
        );
  }

  private async notifyTurn(
    run: Run,
    turns: Turn[],
    index: number,
  ): Promise<void> {
    try {
      await run.onTurn?.([...turns], index);
    } catch (error) {
      logger.error(`The 'onTurn' hook failed: ${error}`);
    }
  }

  private async shouldStop(
    run: Pick<Run, "platform">,
    context: StoppingContext,
  ): Promise<boolean> {
    const { stoppingController } = this.options;
    if (stoppingController) {
      const decision = await stoppingController({
        ...context,
        turns: [...context.turns],
      });
      return decision?.shouldEnd === true;
    }
    const { turns, golden } = context;
    // Nothing has been achieved yet, and asking would delay the opening.
    if (turns.length === 0) return false;
    if (golden.expectedOutcome == null) return false;
    // Confident AI only takes a conversation that the agent spoke last in.
    if (run.platform)
      return (
        turns[turns.length - 1].role === "assistant" &&
        run.platform.isComplete(golden, turns)
      );
    const { is_complete } = await this.generate(
      checkExpectedOutcomePrompt(turns, golden.expectedOutcome),
      completionSchema,
    );
    return is_complete;
  }

  /** `undefined` when the node has been used as often as it can be. */
  private async nextUserTurn(
    position: GraphPosition,
    golden: ConversationalGolden,
    turns: Turn[],
    threadId: string,
    run: Pick<Run, "platform">,
  ): Promise<Emission | undefined> {
    if (position.isExhausted) return undefined;
    const node = position.current;
    // Written from the conversation as it is now, even if it goes on meanwhile.
    const soFar = [...turns];
    const result = await node.action({
      turns: soFar,
      golden,
      threadId,
      language: this.language,
      ...lastTurns(soFar),
      generateUserInput: async (template) => {
        if (run.platform) return run.platform.nextInput(golden, soFar);
        const prompts = resolveTemplate(template);
        const { simulated_input } = await this.generate(
          soFar.length === 0
            ? prompts.simulateFirstUserTurn(golden, this.language)
            : prompts.simulateUserTurn(golden, soFar, this.language),
          simulatedInputSchema,
        );
        return simulated_input;
      },
    });
    return { turn: toUserTurn(result, node), terminal: node.terminal };
  }

  private async followGraph(
    position: GraphPosition,
    reply: string,
  ): Promise<void> {
    const { edges } = position.current;
    if (edges.length === 0) return;
    const { index } = await this.generate(
      classifyEdgePrompt(
        reply,
        edges.map(({ when }) => when),
      ),
      edgeChoiceSchema,
    );
    position.follow(index ?? null);
  }

  // ==========================================
  // The simulator model
  // ==========================================

  private usesPlatform(): boolean {
    const { simulatorModel, simulationGraph, language, voiceConfig } =
      this.options;
    return (
      voiceConfig === undefined &&
      simulatorModel === undefined &&
      simulationGraph === undefined &&
      language === undefined &&
      isConfident()
    );
  }

  /** Before a call or a test run is opened, that it would fail in. */
  private assertReadsImages(goldens: ConversationalGolden[]): void {
    if (this.usesPlatform()) return;
    const hasImages = goldens.some((golden) =>
      checkIfMultimodal(
        [
          golden.scenario,
          golden.expectedOutcome,
          golden.userDescription,
          ...(golden.context ?? []),
          ...turnTexts(golden.turns),
        ].join(" "),
      ),
    );
    if (!hasImages) return;
    const model = this.simulatorModel();
    if (model.supportsMultimodal()) return;
    const alternatives = model.multimodalAlternatives();
    throw new Error(
      `The simulator model '${model.getModelName()}' can't read the images in your goldens.` +
        (alternatives.length > 0
          ? ` Models from this provider that can: ${alternatives.join(", ")}.`
          : ""),
    );
  }

  private simulatorModel(): DeepEvalBaseLLM {
    this.model ??= initializeModel(this.options.simulatorModel).model;
    return this.model;
  }

  private async generate<T>(prompt: string, schema: ZodType<T>): Promise<T> {
    const model = this.simulatorModel();
    // The agent is what's under test, not the user talking to it.
    const { output, cost } = await withoutAutomaticTracing(() =>
      model.generate(prompt, schema),
    );
    // An unpriced call makes the total unknown, rather than too low.
    this.simulationCost =
      cost === null || this.simulationCost === undefined
        ? undefined
        : this.simulationCost + cost;
    return parseModelOutput(output, schema, () => {
      return `The simulator model '${model.getModelName()}' didn't return the JSON it was asked for. Please use a more capable model.`;
    });
  }
}

function resolveMaxUserSimulations({
  maxUserSimulations = DEFAULT_MAX_USER_SIMULATIONS,
}: {
  maxUserSimulations?: number;
}): number {
  if (!(maxUserSimulations > 0))
    throw new Error("'maxUserSimulations' must be greater than 0.");
  return maxUserSimulations;
}

const countUserTurns = (turns: Turn[]) =>
  turns.filter(({ role }) => role === "user").length;

function lastTurns(turns: Turn[]) {
  return {
    lastUserTurn: turns.filter(({ role }) => role === "user").at(-1),
    lastAssistantTurn: turns.filter(({ role }) => role === "assistant").at(-1),
  };
}
