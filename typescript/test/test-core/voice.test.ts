import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { ConversationalGolden, Persona } from "@/dataset";
import { personaFromRecord, serializePersona } from "@/dataset/persona";
import { DeepEvalBaseLLM, DeepEvalBaseSTT, DeepEvalBaseTTS } from "@/models";
import { ConversationSimulator } from "@/simulate";
import { Audio, Turn } from "@/test-case";
import {
  CallbackVoiceConnector,
  ElevenLabsConnector,
  LiveKitConnector,
  VoiceConfig,
  WebSocketConnector,
} from "@/voice";
import { withBackground } from "@/voice/background";
import {
  BaseVoiceConnector,
  StreamingConnector,
} from "@/voice/connectors/base";
import {
  decodeWav,
  encodeWav,
  hasSound,
  resample,
  silence,
  toAudio,
  type Pcm,
} from "@/voice/pcm";
import { safeFolderName } from "@/voice/output";
import { renderCall } from "@/voice/timeline";
import {
  AgentEventQueue,
  listen,
  now,
  countCutOff,
  replyEvents,
  type AgentEvent,
  type ListenOptions,
} from "@/voice/turn";

const RATE = 8000;
const FRAME = RATE / 50;
/** `ms` of a sound at a volume. */
const sound = (ms: number, level = 5000) =>
  new Int16Array((RATE * ms) / 1000).fill(level);
const pcm = (ms: number, level?: number): Pcm => ({
  samples: sound(ms, level),
  sampleRate: RATE,
});

describe("WAV", () => {
  test("round-trips, and mixes channels", () => {
    const samples = new Int16Array([1, -2, 32767, -32768]);
    expect(decodeWav(encodeWav(samples, RATE))).toEqual({
      samples,
      sampleRate: RATE,
    });
    expect(
      decodeWav(encodeWav(new Int16Array([100, 300, -10, -30]), RATE, 2))
        .samples,
    ).toEqual(new Int16Array([200, -20]));
  });

  test("a streamed WAV's made-up length is ignored", () => {
    const wav = encodeWav(sound(20), RATE);
    wav.writeUInt32LE(0xffffffff, 40);
    expect(decodeWav(wav).samples).toHaveLength(FRAME);
  });

  test("anything else is rejected", () => {
    expect(() => decodeWav(Buffer.from("nope"))).toThrow("WAV");
    const eightBit = encodeWav(sound(20), RATE);
    eightBit.writeUInt16LE(8, 34);
    expect(() => decodeWav(eightBit)).toThrow("16-bit");
  });

  test("resampling keeps the length in time", () => {
    expect(resample(pcm(100), 24000)).toHaveLength(2400);
    expect(resample(pcm(100), 4000)).toHaveLength(400);
  });
});

describe("listen", () => {
  const OPTIONS: ListenOptions = {
    sampleRate: RATE,
    silenceThresholdRms: 300,
    endOfTurnSilenceMs: 60,
    startTimeoutS: 0.2,
    maxTurnTimeoutS: 1,
  };
  const run = (events: Partial<AgentEvent>[], options = {}) => {
    const queue = new AgentEventQueue();
    events.forEach((event) => queue.push({ receivedAt: now(), ...event }));
    return { queue, speech: listen(queue, { ...OPTIONS, ...options }) };
  };

  test("a turn is from the first sound to the last", async () => {
    const { speech } = run([
      { audio: sound(20, 0) },
      { audio: sound(20), receivedAt: 5 },
      { audio: sound(20, 0) },
      { audio: sound(20) },
      ...Array(5).fill({ audio: sound(20, 0) }),
      { audio: sound(20) },
    ]);
    const { pcm: heard, startedAt } = await speech;
    expect(startedAt).toBe(5);
    expect(heard?.samples).toHaveLength(3 * FRAME);
  });

  test("silence is only a pause when the agent says when it's done", async () => {
    const { speech } = run(
      [
        { audio: sound(20) },
        ...Array(10).fill({ audio: sound(20, 0) }),
        { audio: sound(20) },
        { turnComplete: true },
      ],
      { endOfTurnSilenceMs: undefined },
    );
    expect((await speech).pcm?.samples).toHaveLength(12 * FRAME);
  });

  test("the last turn's end, arriving late, doesn't end this one", async () => {
    const { speech } = run([
      { turnComplete: true },
      { audio: sound(20) },
      { turnComplete: true },
    ]);
    expect((await speech).pcm).toBeDefined();
  });

  test("an agent that says nothing is given up on", async () => {
    const started = now();
    expect(await run([]).speech).toEqual({});
    expect(now() - started).toBeLessThan(0.6);
  });

  test("a hung-up call ends at once", async () => {
    const started = now();
    await run([{ audio: sound(20) }, { callEnded: true }]).speech;
    expect(now() - started).toBeLessThan(0.15);
  });

  test("time the agent waits on us doesn't count", async () => {
    let held = true;
    setTimeout(() => (held = false), 300);
    const { queue, speech } = run([{ audio: sound(20) }], {
      isHeld: () => held,
      startTimeoutS: 0.1,
    });
    setTimeout(() => {
      queue.push({ receivedAt: now(), audio: sound(20) });
      queue.push({ receivedAt: now(), turnComplete: true });
    }, 350);
    expect((await speech).pcm?.samples).toHaveLength(2 * FRAME);
  });

  test("a transcript just behind the audio is waited for", async () => {
    const { queue, speech } = run(
      [{ audio: sound(20) }, { turnComplete: true }],
      { transcriptGraceS: 0.3 },
    );
    setTimeout(
      () => queue.push({ receivedAt: now(), transcriptSegment: "hello" }),
      30,
    );
    expect((await speech).transcript).toBe("hello");
  });
});

test("a tool call that begins mid-pause doesn't end the turn", async () => {
  let held = false;
  setTimeout(() => (held = true), 100);
  setTimeout(() => (held = false), 1400);
  const queue = new AgentEventQueue();
  queue.push({ receivedAt: now(), audio: sound(20) });
  setTimeout(() => {
    queue.push({ receivedAt: now(), audio: sound(20) });
    queue.push({ receivedAt: now(), turnComplete: true });
  }, 1800);
  const speech = await listen(queue, {
    sampleRate: RATE,
    silenceThresholdRms: 300,
    endOfTurnSilenceMs: 60,
    startTimeoutS: 1,
    maxTurnTimeoutS: 5,
    isHeld: () => held,
  });
  expect(speech.pcm?.samples).toHaveLength(2 * FRAME);
});

test("what the agent finished saying before the caller did is no reply", () => {
  const options = { sampleRate: RATE, silenceThresholdRms: 300 };
  const talking = { receivedAt: 1, audio: sound(20) };
  const quiet = { receivedAt: 1, audio: sound(20, 0) };
  const done = { receivedAt: 1, turnComplete: true };
  expect(countCutOff([talking, done, talking], 3, options)).toBe(2);
  expect(countCutOff([talking, quiet], 3, options)).toBe(0);
  expect(
    countCutOff([talking, quiet], 3, { ...options, endOfTurnSilenceMs: 20 }),
  ).toBe(2);
  // Still going when the caller stopped.
  expect(countCutOff([talking, { ...done, receivedAt: 4 }], 3, options)).toBe(
    0,
  );
});

test("only what belongs to the reply is kept", () => {
  const stale = { receivedAt: 1, transcript: "old" };
  const heard = { receivedAt: 1, providerTranscript: "hi" };
  const quiet = { receivedAt: 1, audio: sound(20, 0) };
  const over = { receivedAt: 2, audio: sound(20) };
  const after = { receivedAt: 4, transcript: "new" };
  expect(replyEvents([stale, heard, quiet, after], 3, 300)).toEqual([
    heard,
    after,
  ]);
  expect(replyEvents([stale, over, after], 3, 300)).toEqual([over, after]);
});

test("a call is laid out as it was heard", async () => {
  const turn = (role: "user" | "assistant", startTime: number, level: number) =>
    new Turn({ role, content: "", audio: toAudio(pcm(100, level), startTime) });
  const turns = [turn("user", 1, 1000), turn("assistant", 1.05, 2000)];
  const mono = decodeWav((await renderCall(turns, "mono")) as Buffer);
  expect(mono.samples).toHaveLength(RATE * 0.15);
  expect([mono.samples[0], mono.samples[500], mono.samples[1100]]).toEqual([
    1000, 3000, 2000,
  ]);
  const stereo = (await renderCall(turns, "stereo")) as Buffer;
  expect(stereo.readUInt16LE(22)).toBe(2);
  // Time before the first clip is kept, and each side has a channel.
  const at = (seconds: number, channel: number) =>
    stereo.readInt16LE(44 + (Math.round(seconds * RATE) * 2 + channel) * 2);
  expect([at(0.5, 0), at(1.02, 0), at(1.02, 1), at(1.12, 1)]).toEqual([
    0, 1000, 0, 2000,
  ]);
});

test("background noise loops underneath the speech", async () => {
  const file = path.join(os.tmpdir(), `noise-${process.pid}.wav`);
  const bed = { samples: Int16Array.of(1000, -1000), sampleRate: RATE };
  fs.writeFileSync(file, await toAudio(bed).getBytes());
  try {
    const speech = {
      samples: Int16Array.of(0, 0, 32767, 5),
      sampleRate: RATE,
    };
    const mixed = await withBackground(speech, { audio: file, volume: 0.5 });
    expect([...mixed.samples]).toEqual([500, -500, 32767, -495]);
    const missing = { audio: "/no/such.wav", volume: 0.5 };
    expect(await withBackground(speech, missing)).toBe(speech);
  } finally {
    fs.rmSync(file);
  }
});

test("a persona's voice behavior is checked, and survives a file", () => {
  const make = (options: object) =>
    new Persona({ characteristics: "Busy.", ...options });
  const persona = make({
    interruptionBehavior: { every: 2, overlap: "insist" },
    backgroundNoise: { audio: "cafe.wav" },
  });
  expect(persona.promptBlock()).toContain("keep talking until the agent stops");
  const saved = JSON.parse(JSON.stringify(serializePersona(persona)));
  expect(saved.interruption_behavior).toEqual({
    every: [2, 2],
    overlap: "insist",
  });
  expect(personaFromRecord(saved)).toEqual(persona);
  expect(() => make({ interruptionBehavior: { every: 0 } })).toThrow("every");
  expect(() => make({ interruptionBehavior: { every: [3, 2] } })).toThrow(
    "higher",
  );
  expect(() =>
    make({ backgroundNoise: { audio: "a.wav", volume: 2 } }),
  ).toThrow("volume");
});

class FakeModel extends DeepEvalBaseLLM {
  async generate(): Promise<any> {
    return { output: { simulated_input: "hello", utterance: "wait" }, cost: 0 };
  }
  getModelName() {
    return "fake";
  }
}
class FakeTTS extends DeepEvalBaseTTS {
  sampleRate = RATE;
  voices: (string | undefined)[] = [];
  async synthesize(_text: string, { voice }: { voice?: string } = {}) {
    this.voices.push(voice);
    return { audio: toAudio(pcm(40)), cost: 0.1 };
  }
  getModelName() {
    return "tts";
  }
}
class FakeSTT extends DeepEvalBaseSTT {
  languages: (string | undefined)[] = [];
  async transcribe(_audio: Audio, { language }: { language?: string } = {}) {
    this.languages.push(language);
    return { text: "transcribed", cost: 0.2 };
  }
  getModelName() {
    return "stt";
  }
}

/** An agent on a line, which says what `replies` has and can speak up itself. */
class FakeLine extends StreamingConnector {
  static calls: FakeLine[] = [];
  protected readonly receiveSampleRate = RATE;
  sampleRate = RATE;
  sent: Int16Array[] = [];
  isConnected = false;
  onConnect?: (line: FakeLine) => void;
  onSend: (line: FakeLine) => void = (line) => line.speak("reply");

  constructor({ maxTurnTimeoutS = 0.3 } = {}) {
    super();
    this.endOfTurnSilenceMs = 60;
    this.maxTurnTimeoutS = maxTurnTimeoutS;
  }
  stopTalking() {
    this.events.push({ receivedAt: now(), interrupted: true });
  }
  speak(transcript?: string, ms = 400) {
    // Longer than a click, which wouldn't count.
    this.events.push({ receivedAt: now(), transcript, audio: sound(ms) });
    this.events.push({ receivedAt: now(), turnComplete: true });
  }
  hangUp() {
    this.endCall();
  }
  async connect() {
    this.resetCall();
    this.sent = [];
    this.isConnected = true;
    FakeLine.calls.push(this);
    this.onConnect?.(this);
  }
  async disconnect() {
    this.isConnected = false;
  }
  protected async sendPcm({ samples }: Pcm) {
    this.sent.push(samples);
    const startedAt = now();
    this.onSend(this);
    return { startedAt, speechEndedAt: startedAt };
  }
}

describe("a voice simulation", () => {
  let folder: string;
  let tts: FakeTTS;
  let stt: FakeSTT;

  beforeEach(() => {
    folder = fs.mkdtempSync(path.join(os.tmpdir(), "voice-"));
    tts = new FakeTTS();
    stt = new FakeSTT();
    FakeLine.calls = [];
    jest.spyOn(console, "log").mockImplementation(() => {});
    jest.spyOn(console, "error").mockImplementation(() => {});
  });
  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(folder, { recursive: true, force: true });
  });

  const simulate = async (
    connector: ConstructorParameters<typeof VoiceConfig>[0]["connector"],
    persona: object = {},
    { config = {}, args = {}, options = {} } = {},
  ) => {
    const simulator = new ConversationSimulator({
      voiceConfig: new VoiceConfig({
        connector,
        ttsModel: tts,
        sttModel: stt,
        outputDir: null,
        ...config,
      }),
      simulatorModel: new FakeModel("fake"),
      ...options,
    });
    const conversations = await simulator.simulate({
      conversationalGoldens: [
        new ConversationalGolden({
          scenario: "A refund.",
          persona: new Persona({ characteristics: "Calm.", ...persona }),
        }),
      ],
      maxUserSimulations: 2,
      showProgress: false,
      ...args,
    });
    return { simulator, conversation: conversations[0], conversations };
  };

  test("fills in the voice fields, and saves the audio", async () => {
    const connector = new CallbackVoiceConnector(async () => toAudio(pcm(40)), {
      sampleRate: RATE,
    });
    const { simulator, conversation } = await simulate(
      connector,
      { voice: "nova", multilingualStt: true },
      { config: { outputDir: folder, recordCall: true } },
    );
    expect(conversation.voice).toBe(true);
    expect(conversation.turns).toHaveLength(4);
    const [user, agent] = conversation.turns;
    expect(user.audio?.startTime).toBeGreaterThanOrEqual(0);
    expect(agent.content).toBe("transcribed");
    expect(agent.latencyMs).toBeGreaterThanOrEqual(0);
    expect(agent.audio?.startTime).toBeGreaterThan(
      user.audio?.startTime as number,
    );
    expect(conversation.audio).toBeInstanceOf(Audio);
    expect(tts.voices).toEqual(["nova", "nova"]);
    expect(stt.languages).toEqual(["auto", "auto"]);
    expect(simulator.ttsCost).toBeCloseTo(0.2);
    expect(simulator.sttCost).toBeCloseTo(0.4);

    const [run] = fs.readdirSync(folder);
    expect(fs.readdirSync(path.join(folder, run)).sort()).toEqual([
      "deepeval-call-recording.wav",
      "deepeval-conversation.wav",
      "deepeval-turn-1-assistant.wav",
      "deepeval-turn-1-user.wav",
      "deepeval-turn-2-assistant.wav",
      "deepeval-turn-2-user.wav",
    ]);
  });

  test("the connector's transcript is used instead of transcribing", async () => {
    const { conversation } = await simulate(new FakeLine());
    expect(conversation.turns[1].content).toBe("reply");
    expect(stt.languages).toEqual([]);
    expect(FakeLine.calls[0].isConnected).toBe(false);
  });

  test("silence isn't transcribed, and isn't a reply", async () => {
    const line = new CallbackVoiceConnector(
      async () => toAudio(silence(0.04, RATE)),
      { sampleRate: RATE },
    );
    const { conversation } = await simulate(line);
    expect(conversation.turns[1]).toMatchObject({ content: "" });
    expect(conversation.turns[1].audio).toBeUndefined();
    expect(stt.languages).toEqual([]);
  });

  const interrupting = {
    interruptionBehavior: { every: [50, 50], overlap: "yield" },
  };

  test("a reply that comes too late doesn't answer the next question", async () => {
    let asked = 0;
    const connector = new CallbackVoiceConnector(
      async () => {
        const reply = ++asked;
        if (reply === 1) await new Promise((done) => setTimeout(done, 500));
        return { audio: toAudio(pcm(100)), transcript: `reply ${reply}` };
      },
      { sampleRate: RATE },
    );
    Object.assign(connector, {
      timing: { endOfTurnSilenceMs: 60, maxTurnTimeoutS: 0.3 },
    });
    const { conversation } = await simulate(connector, interrupting, {
      args: { maxUserSimulations: 3 },
    });
    expect(
      conversation.turns
        .filter(({ role }) => role === "assistant")
        .map(({ content }) => content),
    ).toEqual(["", "reply 2", "reply 3"]);
  });

  test("what the agent gave up on saying is recorded as cut off", async () => {
    class TalksFirst extends FakeLine {
      protected async sendPcm({ samples }: Pcm) {
        this.sent.push(samples);
        const startedAt = now();
        if (this.sent.length === 1) this.speak("one moment");
        await new Promise((done) => setTimeout(done, 50));
        const speechEndedAt = now();
        this.speak("reply");
        return { startedAt, speechEndedAt };
      }
    }
    const { conversation } = await simulate(
      new TalksFirst({ maxTurnTimeoutS: 2 }),
      interrupting,
      { args: { maxUserSimulations: 1 } },
    );
    expect(conversation.turns).toHaveLength(3);
    expect(conversation.turns[1]).toMatchObject({
      role: "assistant",
      interrupted: true,
      metadata: { intended_content: "one moment" },
    });
    expect(conversation.turns[2].content).toBe("reply");
  });

  test("speaksFirst: false waits for the greeting", async () => {
    const line = new FakeLine();
    line.onConnect = (call) => call.speak("welcome");
    const { conversation } = await simulate(line, { speaksFirst: false });
    expect(conversation.turns[0]).toMatchObject({
      role: "assistant",
      content: "welcome",
    });
    expect(conversation.turns[1].role).toBe("user");
  });

  test("what the agent says unprompted is recorded, in order", async () => {
    const line = new FakeLine();
    line.onSend = (call) => {
      call.speak("reply");
      if (call.sent.length === 1)
        setTimeout(() => call.speak("anything else?"), 0);
    };
    const { conversation } = await simulate(line);
    expect(conversation.turns.map(({ role }) => role)).toEqual([
      "user",
      "assistant",
      "user",
      "assistant",
    ]);
    expect(conversation.turns[1].content).toBe("reply anything else?");
  });

  test("a hung-up call ends the conversation", async () => {
    const line = new FakeLine();
    line.onSend = (call) => {
      call.speak("bye");
      call.hangUp();
    };
    const { conversation } = await simulate(
      line,
      {},
      { args: { maxUserSimulations: 9 } },
    );
    expect(conversation.turns.map(({ content }) => content)).toEqual([
      "hello",
      "bye",
    ]);
    expect(conversation.metadata).toMatchObject({
      "Stop reason": "The agent ended the call",
    });
  });

  test("a muted caller sends silence, and hangs up on silence", async () => {
    const line = new FakeLine();
    line.onSend = () => {};
    const { conversation } = await simulate(
      line,
      { muted: true, holdTimeout: 0.2 },
      { args: { maxUserSimulations: 9 } },
    );
    expect(tts.voices).toEqual([]);
    expect(
      FakeLine.calls[0].sent.every(
        (samples) => !hasSound({ samples, sampleRate: RATE }),
      ),
    ).toBe(true);
    expect(conversation.metadata?.["Stop reason"]).toContain("silence");
  });

  test("each call has a connector of its own, and all are closed", async () => {
    const line = new FakeLine();
    const conversationalGoldens = [1, 2, 3].map(
      () => new ConversationalGolden({ scenario: "x", name: "../same" }),
    );
    await simulate(
      line,
      {},
      { args: { conversationalGoldens }, config: { outputDir: folder } },
    );
    expect(new Set(FakeLine.calls).size).toBe(3);
    expect(FakeLine.calls).not.toContain(line);
    expect(FakeLine.calls.some((call) => call.isConnected)).toBe(false);
    const [run] = fs.readdirSync(folder);
    expect(fs.readdirSync(path.join(folder, run))).toHaveLength(3);
  });

  describe("a caller who interrupts", () => {
    /** Says something long, and does `onInterrupted` when it's talked over. */
    const talkative = (onInterrupted: (line: FakeLine) => void) => {
      const line = new FakeLine({ maxTurnTimeoutS: 5 });
      line.onSend = (call) => {
        if (call.sent.length === 1)
          call.speak("all of what it meant to say", 1500);
        else onInterrupted(call);
      };
      return line;
    };
    const persona = (overlap = "yield") => ({
      interruptionBehavior: { every: 1, overlap },
    });
    const twice = { args: { maxUserSimulations: 2 } };

    test("cuts off an agent that gives way", async () => {
      const { conversation } = await simulate(
        talkative((line) => {
          line.stopTalking();
          setTimeout(() => line.speak("sorry, go on"), 300);
        }),
        persona(),
        twice,
      );
      const [, cutOff, interruption, reply] = conversation.turns;
      expect(conversation.turns.map(({ role }) => role)).toEqual([
        "user",
        "assistant",
        "user",
        "assistant",
      ]);
      expect(cutOff).toMatchObject({
        interrupted: true,
        content: "transcribed",
        metadata: { intended_content: "all of what it meant to say" },
      });
      expect(cutOff.audio?.duration).toBeLessThan(1);
      expect(interruption).toMatchObject({
        content: "wait",
        metadata: { barge_in: true },
      });
      expect(interruption.audio?.startTime).toBeGreaterThan(
        cutOff.audio?.startTime as number,
      );
      expect(reply.content).toBe("sorry, go on");
      expect(reply.interrupted).toBeUndefined();
    });

    test("backs off when the agent goes on", async () => {
      const { conversation } = await simulate(
        talkative(() => {}),
        persona(),
        twice,
      );
      const [, reply, interruption] = conversation.turns;
      expect(reply.content).toBe("all of what it meant to say");
      expect(reply.interrupted).toBeUndefined();
      expect(reply.audio?.duration).toBeCloseTo(1.5);
      expect(interruption.metadata).toEqual({
        barge_in: true,
        frustrated: true,
      });
    });

    test("leaves a short reply alone, and cuts in on the next", async () => {
      const line = new FakeLine({ maxTurnTimeoutS: 5 });
      line.onSend = (call) => {
        if (call.sent.length === 3) {
          call.stopTalking();
          call.speak("yes?", 100);
        } else {
          call.speak("reply", call.sent.length === 1 ? 200 : 1500);
        }
      };
      const { conversation } = await simulate(line, persona(), {
        args: { maxUserSimulations: 3 },
      });
      const replies = conversation.turns.filter(
        ({ role }) => role === "assistant",
      );
      expect(replies.map(({ interrupted }) => interrupted)).toEqual([
        undefined,
        true,
        undefined,
      ]);
    });

    test("works with an agent in this process", async () => {
      const agent = new CallbackVoiceConnector(
        async () => toAudio({ samples: sound(1200), sampleRate: RATE }),
        { sampleRate: RATE },
      );
      const { conversation } = await simulate(agent, persona(), twice);
      expect(conversation.turns.map((turn) => turn.interrupted)).toEqual([
        undefined,
        true,
        undefined,
        undefined,
      ]);
    });

    test("an agent that fails ends the simulation", async () => {
      const agent = new CallbackVoiceConnector(async () => {
        throw new Error("agent down");
      });
      await expect(simulate(agent, persona())).rejects.toThrow("agent down");
    });

    test("needs a connector that hears both sides", async () => {
      class HalfDuplex extends BaseVoiceConnector {
        async connect() {}
        async disconnect() {}
        async exchangeTurn() {
          return { transcript: "hi" };
        }
      }
      await expect(simulate(new HalfDuplex(), persona())).rejects.toThrow(
        "HalfDuplex",
      );
    });
  });

  test("runs that start together don't overwrite each other", async () => {
    const run = () =>
      simulate(new FakeLine(), {}, { config: { outputDir: folder } });
    await run();
    await run();
    expect(fs.readdirSync(folder)).toHaveLength(2);
  });

  test("a failure still hangs up", async () => {
    const line = new FakeLine();
    line.onSend = () => {
      throw new Error("line dropped");
    };
    await expect(simulate(line)).rejects.toThrow("line dropped");
    expect(FakeLine.calls[0].isConnected).toBe(false);
  });

  test("calls that would share a room are refused before any starts", async () => {
    const connector = new LiveKitConnector({
      url: "wss://x",
      apiKey: "k",
      apiSecret: "s",
      roomName: "one",
    });
    const conversationalGoldens = [1, 2].map(
      () => new ConversationalGolden({ scenario: "x" }),
    );
    await expect(
      simulate(connector, {}, { args: { conversationalGoldens } }),
    ).rejects.toThrow("maxConcurrent");
  });
});

describe("connectors", () => {
  test("a function takes a turnDetection, and only a known one", () => {
    const create = (turnDetection: string) => () =>
      new CallbackVoiceConnector(async () => toAudio(pcm(1)), {
        turnDetection: turnDetection as "patient",
      });
    expect(create("patient")().openLine().maxTurnTimeoutS).toBe(120);
    expect(create("slow")).toThrow("turnDetection");
  });

  test("LiveKit needs credentials, or a token", () => {
    for (const name of ["URL", "API_KEY", "API_SECRET"])
      delete process.env[`LIVEKIT_${name}`];
    expect(() => new LiveKitConnector({ url: "wss://x" })).toThrow("apiSecret");
    expect(
      () => new LiveKitConnector({ url: "wss://x", token: "t" }),
    ).not.toThrow();
  });

  test("a WebSocket agent's messages are read by the keys given", () => {
    const connector = new WebSocketConnector({
      url: "ws://x",
      receiveAudioKey: "data.audio",
      receiveTranscriptKey: "text",
      turnCompleteType: "done",
    }) as unknown as { decodeMessage(data: string): Record<string, unknown> };
    const audio = Buffer.from([1, 0, 2, 0]).toString("base64");
    expect(
      connector.decodeMessage(
        JSON.stringify({ data: { audio }, text: "hi", type: "done" }),
      ),
    ).toMatchObject({
      audio: new Int16Array([1, 2]),
      transcript: "hi",
      turnComplete: true,
    });
    expect(connector.decodeMessage("not json").audio).toBeUndefined();
  });

  test("an ElevenLabs agent that doesn't use PCM is refused", () => {
    const connector = new ElevenLabsConnector({
      agentId: "a",
    }) as unknown as { decodeMessage(data: string): unknown };
    const metadata = (format: string) =>
      JSON.stringify({
        type: "conversation_initiation_metadata",
        conversation_initiation_metadata_event: {
          agent_output_audio_format: format,
        },
      });
    expect(connector.decodeMessage(metadata("pcm_16000"))).toEqual({
      ready: true,
    });
    expect(() => connector.decodeMessage(metadata("ulaw_8000"))).toThrow("PCM");
    expect(
      () => new ElevenLabsConnector({ agentId: "a", region: "mars" }),
    ).toThrow("region");
  });
});

test("a recording's folder can't leave the output folder", () => {
  expect(safeFolderName("../../etc")).not.toContain("/");
  expect(safeFolderName("..")).toBe("_");
  expect(safeFolderName("Ana's café 1")).toBe("Ana_s café 1");
});
