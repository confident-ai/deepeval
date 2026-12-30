// Shows simulated conversations on Confident AI as they happen, in a test run
// that evaluating them finishes. The part of `deepeval/test_run/stream.py` that
// a simulation needs.
//
// It never gets in the way: a stream that can't finish a run leaves it to be
// uploaded at the end, as it is without one.

import { randomUUID } from "node:crypto";
import {
  Api,
  Endpoints,
  HttpMethods,
  isApiUnreachable,
  type RequestOptions,
} from "@/confident/api";
import { getSettings } from "@/config/settings";
import type { ConversationalGolden } from "@/dataset/golden";
import { convertTool, convertTurn } from "@/evaluate/confident";
import type { PersistedCase } from "@/evaluate/confident";
import { defaultTestRunIdentifier } from "@/evaluate/test-run/identifier";
import { getLogger } from "@/logger";
import { ConversationalTestCase, LLMTestCase, type Turn } from "@/test-case";
import { getIsRunningDeepEval, isConfident } from "@/utils";

const logger = getLogger("deepeval.test-run.stream");

const BATCH_WINDOW_MS = 500;
const MAX_EVENTS_PER_REQUEST = 25;
/** The platform gives up on a run it hasn't heard from in five minutes. */
const HEARTBEAT_MS = 30_000;
const REQUEST_TIMEOUT_MS = 30_000;
const STOP_TIMEOUT_MS = 10_000;
const COMPLETE_TIMEOUT_MS = 300_000;
/** How long to wait for what hasn't been sent, when the run ends. */
const FLUSH_TIMEOUT_MS = 60_000;
const STOP_FLUSH_TIMEOUT_MS = 3_000;
const MAX_SEND_ATTEMPTS = 3;
const SIGNALS = ["SIGINT", "SIGTERM"] as const;
const MAX_REJECTIONS = 3;
const MAX_REPAIR_ROUNDS = 2;
/** How long after the last simulation its run waits to be evaluated. */
const UNCLAIMED_TIMEOUT_MS = 10 * 60_000;

type StreamEvent = Record<string, unknown>;

export interface StreamedRun {
  link: string | null;
  testRunId: string;
}

/** A run that a simulation has started and nothing has evaluated yet. */
let open: SimulationStream | undefined;

export class SimulationStream {
  private readonly api = new Api();
  private readonly conversations = new Set<string>();
  private readonly started: Promise<StreamedRun | undefined>;
  private events: StreamEvent[] = [];
  /** Sends one after another, so that events arrive in order. */
  private sending: Promise<void> = Promise.resolve();
  private batchTimer?: NodeJS.Timeout;
  private readonly heartbeat: NodeJS.Timeout;
  private rejections = 0;
  private simulations = 0;
  private unclaimedTimer?: NodeJS.Timeout;
  private isClosed = false;
  /** Set once it has taken too long to send what's left. */
  private hasGivenUp = false;
  /** What the run is called on Confident AI, unless it's given a name. */
  readonly name = defaultTestRunIdentifier(new Date());

  /** Joins the open run, as several simulations can be evaluated together. */
  static open(): { stream: SimulationStream; isNew: boolean } | undefined {
    if (open) return { stream: open, isNew: false };
    if (
      // The command posts one run with everything in it.
      getIsRunningDeepEval() ||
      !isConfident() ||
      !getSettings().CONFIDENT_TEST_RUN_STREAMING
    )
      return undefined;
    open = new SimulationStream();
    return { stream: open, isNew: true };
  }

  /** The open run, for an evaluation of its conversations to finish. */
  static claim(
    testCases: (LLMTestCase | ConversationalTestCase)[],
  ): SimulationStream | undefined {
    const stream = open;
    const isItsOwn = testCases.some(
      (testCase) =>
        testCase instanceof ConversationalTestCase &&
        testCase._streamUuid !== undefined &&
        stream?.conversations.has(testCase._streamUuid),
    );
    if (!stream || !isItsOwn) return undefined;
    // A signal still cancels it, until it's finished.
    open = undefined;
    clearTimeout(stream.unclaimedTimer);
    return stream;
  }

  simulationStarted(): void {
    this.simulations++;
    clearTimeout(this.unclaimedTimer);
  }

  /**
   * A server never exits, so a run that nothing evaluates would stay open, and
   * every later simulation would join it. One evaluated after this is uploaded
   * as a run of its own.
   */
  simulationEnded(): void {
    this.simulations--;
    if (this.simulations > 0 || open !== this) return;
    this.unclaimedTimer = setTimeout(
      () => void this.stop("cancelled"),
      UNCLAIMED_TIMEOUT_MS,
    );
    this.unclaimedTimer.unref();
  }

  /** For when an evaluation has nothing to finish it with. */
  async stopUnlessFinished(): Promise<void> {
    if (!this.isClosed) await this.stop("cancelled");
  }

  private constructor() {
    this.started = this.start();
    this.heartbeat = setInterval(() => this.flush(true), HEARTBEAT_MS);
    this.heartbeat.unref();
    process.once("beforeExit", this.cancelUnclaimed);
    for (const signal of SIGNALS) process.once(signal, this.cancelOnSignal);
  }

  private async start(): Promise<StreamedRun | undefined> {
    try {
      const { data, link } = await this.send(
        Endpoints.TEST_RUN_STREAM_ENDPOINT,
        { conversational: true, identifier: this.name },
        { timeoutMs: STOP_TIMEOUT_MS },
      );
      if (!data?.id) return undefined;
      if (link) console.log(`\n» Watch the simulation live at ${link}`);
      return { link: link ?? null, testRunId: data.id };
    } catch (error) {
      logger.debug(`Streaming isn't available: ${error}`);
      return undefined;
    }
  }

  // ==========================================
  // What's sent
  // ==========================================

  /** Returns the id of the conversation in this run. */
  conversationStarted(golden: ConversationalGolden, index: number): string {
    const testCaseUuid = randomUUID();
    this.conversations.add(testCaseUuid);
    this.add(() => ({
      type: "CONVERSATIONAL_TEST_CASE_STARTED",
      testCaseUuid,
      conversationalTestCase: {
        name: golden.name ?? `conversational_test_case_${index}`,
        scenario: golden.scenario,
        expectedOutcome: golden.expectedOutcome,
        userDescription: golden.userDescription,
        context: golden.context,
        expectedTools: golden.expectedTools?.map(convertTool),
        metadata: golden.additionalMetadata,
        turns: (golden.turns ?? []).map(convertTurn),
      },
      metrics: [],
      simulating: true,
    }));
    return testCaseUuid;
  }

  /** `turns` is the whole conversation so far. */
  turnAdded(testCaseUuid: string, turns: Turn[]): void {
    this.add(() => ({
      type: "CONVERSATIONAL_TEST_CASE_TURNS",
      testCaseUuid,
      turns: turns.map(convertTurn),
    }));
  }

  private add(eventOf: () => StreamEvent): void {
    if (this.isClosed || this.rejections >= MAX_REJECTIONS) return;
    try {
      this.events.push(eventOf());
    } catch (error) {
      // Such as a tool call that isn't valid, which the agent can go on with.
      logger.debug(`Couldn't stream an event: ${error}`);
      return;
    }
    if (this.events.length >= MAX_EVENTS_PER_REQUEST) {
      this.flush();
      return;
    }
    this.batchTimer ??= setTimeout(() => this.flush(), BATCH_WINDOW_MS);
  }

  private flush(isHeartbeat = false): Promise<void> {
    clearTimeout(this.batchTimer);
    this.batchTimer = undefined;
    const events = this.events.splice(0);
    if (events.length > 0 || isHeartbeat)
      this.sending = this.sending.then(() => this.post(events));
    return this.sending;
  }

  private async post(events: StreamEvent[]): Promise<void> {
    const run = await this.started;
    if (!run || this.hasGivenUp || this.rejections >= MAX_REJECTIONS) return;
    try {
      await this.send(
        Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT,
        { events },
        { timeoutMs: REQUEST_TIMEOUT_MS, maxAttempts: MAX_SEND_ATTEMPTS },
        run.testRunId,
      );
      this.rejections = 0;
    } catch (error) {
      if (!isApiUnreachable(error)) this.rejections++;
      logger.debug(`Couldn't stream to Confident AI: ${error}`);
    }
  }

  private send(
    endpoint: Endpoints,
    body: Record<string, unknown>,
    options: RequestOptions,
    testRunId = "",
  ): Promise<{ data?: any; link?: string | null }> {
    return this.api.sendRequest(
      HttpMethods.POST,
      endpoint.replace(":testRunId", testRunId),
      body,
      undefined,
      undefined,
      undefined,
      undefined,
      options,
    );
  }

  // ==========================================
  // How it ends
  // ==========================================

  /**
   * End the run with these results. `undefined` when that can't be done, and they
   * have to be uploaded as a run of their own.
   */
  async complete(
    summary: Record<string, unknown>,
    cases: PersistedCase[],
  ): Promise<StreamedRun | undefined> {
    const run = await this.close(FLUSH_TIMEOUT_MS);
    if (!run || this.rejections >= MAX_REJECTIONS) return undefined;
    const byUuid = new Map<string, PersistedCase>();
    for (const each of cases) {
      const { streamUuid } = each;
      // One that's evaluated twice is two test cases.
      const isNew = streamUuid !== undefined && !byUuid.has(streamUuid);
      byUuid.set(isNew ? streamUuid : randomUUID(), each);
    }
    const body = { ...summary, testCaseUuids: [...byUuid.keys()] };
    let unsent = [...byUuid.keys()];
    try {
      for (let round = 0; round <= MAX_REPAIR_ROUNDS; round++) {
        await this.sendResults(unsent, byUuid, run.testRunId);
        const { data, link } = await this.send(
          Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT,
          body,
          { timeoutMs: COMPLETE_TIMEOUT_MS },
          run.testRunId,
        );
        unsent = data?.missingTestCaseUuids ?? [];
        if (unsent.length === 0)
          return { link: link ?? run.link, testRunId: run.testRunId };
      }
    } catch (error) {
      logger.debug(`Couldn't finish the streamed run: ${error}`);
    }
    return undefined;
  }

  private async sendResults(
    uuids: string[],
    cases: Map<string, PersistedCase>,
    testRunId: string,
  ): Promise<void> {
    const events = uuids.flatMap((testCaseUuid): StreamEvent[] => {
      const each = cases.get(testCaseUuid);
      if (!each) return [];
      const { order: _order, ...entry } = each.entry;
      return [
        each.conversational
          ? {
              type: "CONVERSATIONAL_TEST_CASE_COMPLETED",
              testCaseUuid,
              conversationalTestCase: entry,
            }
          : { type: "TEST_CASE_COMPLETED", testCaseUuid, testCase: entry },
      ];
    });
    for (let i = 0; i < events.length; i += MAX_EVENTS_PER_REQUEST)
      await this.send(
        Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT,
        { events: events.slice(i, i + MAX_EVENTS_PER_REQUEST) },
        { timeoutMs: REQUEST_TIMEOUT_MS },
        testRunId,
      );
  }

  /** Stop the run early, keeping what was sent. */
  async stop(reason: "cancelled" | "failed"): Promise<void> {
    const run = await this.close(STOP_FLUSH_TIMEOUT_MS);
    if (!run) return;
    try {
      await this.send(
        reason === "failed"
          ? Endpoints.TEST_RUN_STREAM_FAIL_ENDPOINT
          : Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT,
        {},
        { timeoutMs: STOP_TIMEOUT_MS, maxAttempts: 1 },
        run.testRunId,
      );
    } catch (error) {
      logger.debug(`Couldn't stop the streamed run: ${error}`);
    }
  }

  private async close(
    flushTimeoutMs: number,
  ): Promise<StreamedRun | undefined> {
    this.release();
    clearInterval(this.heartbeat);
    const flushed = this.flush();
    this.isClosed = true;
    // Until it's created there's no run to send anything to, or to stop.
    const run = await within(STOP_TIMEOUT_MS, this.started);
    if (run) await within(flushTimeoutMs, flushed);
    this.hasGivenUp = true;
    return run;
  }

  private release(): void {
    if (open === this) open = undefined;
    clearTimeout(this.unclaimedTimer);
    process.off("beforeExit", this.cancelUnclaimed);
    for (const signal of SIGNALS) process.off(signal, this.cancelOnSignal);
  }

  /** Nothing evaluated it, so it would look like it's still going. */
  private readonly cancelUnclaimed = () => void this.stop("cancelled");

  private readonly cancelOnSignal = async (signal: NodeJS.Signals) => {
    console.log(
      "Cancelling this test run on Confident AI... (press Ctrl+C again to stop waiting)",
    );
    await this.stop("cancelled");
    // Listening for the signal is what kept it from ending the process. That's
    // left to any other listener, which has been told as well.
    if (process.listenerCount(signal) === 0) process.kill(process.pid, signal);
  };
}

/** `undefined` if it takes longer. */
async function within<T>(
  milliseconds: number,
  promise: Promise<T>,
): Promise<T | undefined> {
  let timer: NodeJS.Timeout | undefined;
  const expired = new Promise<undefined>((resolve) => {
    timer = setTimeout(() => resolve(undefined), milliseconds);
  });
  try {
    return await Promise.race([promise, expired]);
  } finally {
    clearTimeout(timer);
  }
}
