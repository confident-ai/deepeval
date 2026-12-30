import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { ConversationalGolden, Persona } from "@/dataset";
import { personaFromRecord, serializePersona } from "@/dataset/persona";
import { DeepEvalBaseLLM, DeepEvalBaseSTT, DeepEvalBaseTTS } from "@/models";
import { initializeTtsModel } from "@/models/speech";
import { ConversationSimulator } from "@/simulate";
import { Audio, Turn } from "@/test-case";
import {
  CallbackVoiceConnector,
  ElevenLabsConnector,
  LiveKitConnector,
  LiveKitProvider,
  PhoneConnector,
  PipecatConnector,
  SIPConnector,
  TwilioProvider,
  VapiConnector,
  VoiceConfig,
  WebRTCConnector,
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
import {
  decodeFrame,
  encodeAudioFrame,
  encodeMessageFrame,
} from "@/voice/connectors/pipecat-frames";
import { decodeMulaw, encodeMulaw } from "@/voice/mulaw";
import { readText } from "@/voice/connectors/webrtc";
import { readAnswer, readCandidate } from "@/voice/connectors/webrtc-signaling";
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

/** Stands in for LiveKit, which isn't installed. */
const mockLiveKit = {
  room: undefined as any,
  track: { kind: 1 } as any,
  identity: "agent",
  /** The calls placed, and what to answer them with. */
  dialed: [] as any[][],
  dialError: undefined as Error | undefined,
  deleted: [] as string[],
};
/** Stands in for `werift` and `opusscript`, with audio that's "encoded" as is. */
const mockWebRTC = { peer: undefined as any, sent: [] as Int16Array[] };
jest.mock(
  "werift",
  () => ({
    RTCPeerConnection: class {
      localDescription?: object;
      candidates: object[] = [];
      channel?: any;
      onState?: (state: string) => void;
      connectionStateChange = {
        subscribe: (listener: any) => (this.onState = listener),
      };
      ontrack?: (event: object) => void;
      constructor(readonly options: object) {
        mockWebRTC.peer = this;
      }
      addTransceiver() {}
      createDataChannel(label: string) {
        this.channel = { label, readyState: "open", send: jest.fn() };
        return this.channel;
      }
      async createOffer() {
        return { sdp: "v=offer" };
      }
      async setLocalDescription(description: object) {
        this.localDescription = description;
      }
      async setRemoteDescription() {
        setTimeout(() => {
          this.onState?.("connected");
          this.ontrack?.({
            track: {
              kind: "audio",
              onReceiveRtp: {
                subscribe: (listener: any) => ((this as any).say = listener),
              },
            },
          });
        }, 0);
      }
      async addIceCandidate(candidate: object) {
        this.candidates.push(candidate);
      }
      async close() {}
    },
    MediaStreamTrack: class {
      writeRtp({ payload }: { payload: Buffer }) {
        mockWebRTC.sent.push(new Int16Array(new Uint8Array(payload).buffer));
      }
    },
    RtpPacket: class {
      constructor(
        readonly header: object,
        readonly payload: Buffer,
      ) {}
    },
    RtpHeader: class {},
    useOPUS: () => ({}),
  }),
  { virtual: true },
);
jest.mock(
  "opusscript",
  () =>
    class {
      encode = (audio: Buffer) => audio;
      decode = (audio: Buffer) => audio;
      delete() {}
    },
  { virtual: true },
);
jest.mock(
  "livekit-server-sdk",
  () => ({
    AccessToken: class {
      addGrant() {}
      async toJwt() {
        return "token";
      }
    },
    SipClient: class {
      async createSipParticipant(...call: any[]) {
        mockLiveKit.dialed.push(call);
        if (mockLiveKit.dialError) throw mockLiveKit.dialError;
      }
    },
    RoomServiceClient: class {
      async deleteRoom(name: string) {
        mockLiveKit.deleted.push(name);
      }
    },
  }),
  { virtual: true },
);
jest.mock(
  "@livekit/rtc-node",
  () => {
    class Room {
      remoteParticipants = new Map();
      localParticipant?: object;
      handlers: Record<string, (...args: any[]) => void> = {};
      onText?: (reader: object, sender: object) => void;
      on(event: string, handler: (...args: any[]) => void) {
        this.handlers[event] = handler;
      }
      registerTextStreamHandler(_topic: string, handler: any) {
        this.onText = handler;
      }
      async connect(_url: string, token: string) {
        mockLiveKit.room = this;
        this.localParticipant = {
          identity: token,
          publishTrack: async () => {},
        };
        const { identity } = mockLiveKit;
        const agent = { identity, kind: 4, attributes: {} };
        setTimeout(
          () =>
            this.handlers.trackSubscribed(
              mockLiveKit.track,
              { name: "voice" },
              agent,
            ),
          0,
        );
      }
      async disconnect() {}
    }
    class AudioSource {
      async captureFrame() {}
      async waitForPlayout() {}
      async close() {}
    }
    class AudioStream {
      constructor(track: any) {
        return new ReadableStream({
          start: (controller) => (track.controller = controller),
        });
      }
    }
    return {
      Room,
      AudioSource,
      AudioStream,
      AudioFrame: class {},
      TrackPublishOptions: class {},
      LocalAudioTrack: { createAudioTrack: () => ({}) },
      TrackSource: { SOURCE_MICROPHONE: 2 },
      TrackKind: { KIND_AUDIO: 1 },
      ParticipantKind: { AGENT: 4 },
      DisconnectReason: { 3: "SERVER_SHUTDOWN", 5: "ROOM_DELETED" },
    };
  },
  { virtual: true },
);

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
  lose(reason: string) {
    this.endCall(reason);
  }
  hearAt(receivedAt: number, ms: number) {
    this.events.push({ receivedAt, audio: sound(ms) });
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

  test("the agent's last words before it hangs up are kept", async () => {
    const line = new FakeLine();
    line.onSend = (call) => {
      call.speak("reply");
      setTimeout(() => {
        call.speak("goodbye");
        call.hangUp();
      }, 450);
    };
    const { conversation } = await simulate(
      line,
      {},
      {
        args: { maxUserSimulations: 9 },
        // Longer than it takes the agent to say so.
        options: {
          stoppingController: () =>
            new Promise((done) => setTimeout(() => done(undefined), 600)),
        },
      },
    );
    expect(conversation.turns.map(({ content }) => content)).toEqual([
      "hello",
      "reply goodbye",
    ]);
  });

  test("a call that's cut off isn't taken for a hang-up", async () => {
    const line = new FakeLine();
    line.onSend = (call) => call.lose("connection reset");
    const { conversation } = await simulate(line);
    expect(conversation.metadata?.["Stop reason"]).toBe("connection reset");
  });

  test("an agent can return the same audio every time", async () => {
    const reply = toAudio(pcm(40));
    const { conversation } = await simulate(
      new CallbackVoiceConnector(() => reply, { sampleRate: RATE }),
    );
    const [, first, , second] = conversation.turns;
    expect(second.audio?.startTime).toBeGreaterThan(
      first.audio?.startTime as number,
    );
    expect(reply.startTime).toBeUndefined();
  });

  test("the golden's own audio isn't part of the call's recording", async () => {
    const earlier = [
      new Turn({ role: "user", content: "a", audio: toAudio(pcm(5000), 0) }),
      new Turn({
        role: "assistant",
        content: "b",
        // Can't be mixed either.
        audio: Audio.fromBytes(Buffer.from("ID3"), { mimeType: "audio/mpeg" }),
      }),
    ];
    const { conversation } = await simulate(
      new CallbackVoiceConnector(() => toAudio(pcm(40)), { sampleRate: RATE }),
      {},
      {
        config: { recordCall: true },
        args: {
          maxUserSimulations: 1,
          conversationalGoldens: [
            new ConversationalGolden({ scenario: "x", turns: earlier }),
          ],
        },
      },
    );
    expect(conversation.turns).toHaveLength(4);
    const recording = decodeWav(await conversation.audio!.getBytes());
    expect(recording.samples.length / RATE).toBeLessThan(2);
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

    test("hears a reply out that began before it was listened for", async () => {
      class Answers extends FakeLine {
        protected async sendPcm({ samples }: Pcm) {
          this.sent.push(samples);
          const startedAt = now();
          // Heard only now, but said over the last while.
          for (let i = 0; i < 40; i++) this.hearAt(startedAt + i * 0.02, 20);
          await new Promise((done) => setTimeout(done, 700));
          return { startedAt, speechEndedAt: startedAt };
        }
      }
      const { conversation } = await simulate(
        new Answers({ maxTurnTimeoutS: 3 }),
        { interruptionBehavior: { every: 50 } },
        { args: { maxUserSimulations: 1 } },
      );
      expect(conversation.turns).toHaveLength(2);
      expect(conversation.turns[1].audio?.duration).toBeCloseTo(0.8);
    });

    test("says it again to an agent that talked through it", async () => {
      const { conversation } = await simulate(
        talkative((line) => {
          if (line.sent.length === 3) line.speak("yes?");
        }),
        persona(),
        { args: { maxUserSimulations: 3 } },
      );
      const [, , interruption, repeat, reply] = conversation.turns;
      expect(interruption.metadata?.barge_in).toBe(true);
      expect(repeat).toMatchObject({ role: "user", content: "wait" });
      expect(repeat.metadata).toBeUndefined();
      expect(repeat.audio?.startTime).toBeGreaterThan(
        interruption.audio?.startTime as number,
      );
      expect(reply.content).toBe("yes?");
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

  test("goldens whose names a file system can't tell apart have a folder each", async () => {
    const conversationalGoldens = ["Refund", "a", "a-3", "a", "refund"].map(
      (name) => new ConversationalGolden({ scenario: "x", name }),
    );
    await simulate(
      new FakeLine(),
      {},
      {
        args: { conversationalGoldens, maxUserSimulations: 1 },
        config: { outputDir: folder },
      },
    );
    const [run] = fs.readdirSync(folder);
    expect(fs.readdirSync(path.join(folder, run))).toHaveLength(5);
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

  describe("a LiveKit call", () => {
    const say = (sender: string, text: string, isFinal: boolean, id = text) =>
      mockLiveKit.room.onText(
        {
          info: {
            attributes: {
              "lk.transcription_final": String(isFinal),
              "lk.segment_id": id,
            },
          },
          readAll: async () => text,
        },
        { identity: sender },
      );
    const connect = async () => {
      const connector = new LiveKitConnector({
        url: "wss://x",
        token: "alice",
      });
      await connector.connect();
      return connector;
    };

    test("knows who said what, and drops anyone else", async () => {
      const connector = await connect();
      const turn = connector.exchangeTurn(toAudio(pcm(40)));
      await new Promise((done) => setTimeout(done, 20));
      say("alice", "where is", false);
      say("alice", "where is it?", true);
      say("observer", "hm", true);
      // An agent's text doesn't arrive marked as final.
      say("agent", "On its way.", false, "1");
      say("agent", "On its way.", true, "1");
      mockLiveKit.track.controller.enqueue({
        data: new Int16Array(48000 * 0.4).fill(5000),
      });
      expect(await turn).toMatchObject({
        transcript: "On its way.",
        providerTranscript: "where is it?",
      });
      await connector.disconnect();
    });

    test("tells a lost connection from a hang-up", async () => {
      jest.spyOn(console, "error").mockImplementation(() => {});
      const lost = await connect();
      mockLiveKit.room.handlers.disconnected(3);
      expect(lost.callEnded).toBe(true);
      expect(lost.endReason).toContain("SERVER_SHUTDOWN");
      const hungUp = await connect();
      mockLiveKit.room.handlers.disconnected(5);
      expect(hungUp.callEnded).toBe(true);
      expect(hungUp.endReason).toBeUndefined();
    });
  });

  test("a turn of an ElevenLabs agent can have several responses", async () => {
    const connector = new ElevenLabsConnector({
      agentId: "a",
      clientTools: { lookup: () => ({ status: "shipped" }) },
    }) as any;
    const sent: string[] = [];
    connector.send = (message: string) => sent.push(message);
    const read = (message: object) =>
      connector.decodeMessage(JSON.stringify(message));
    expect(
      read({
        type: "agent_response",
        agent_response_event: { agent_response: "Let me look." },
      }),
    ).toEqual({ transcriptSegment: "Let me look." });
    read({
      type: "client_tool_call",
      client_tool_call: { tool_name: "lookup", tool_call_id: "1" },
    });
    await new Promise((done) => setTimeout(done, 5));
    // It only takes text.
    expect(JSON.parse(sent[0])).toMatchObject({
      result: '{"status":"shipped"}',
      is_error: false,
    });
  });

  test("an error never has a key in it", async () => {
    const connector = new ElevenLabsConnector({
      agentId: "a",
      apiKey: "sk_SECRET\n123",
    });
    const error = await connector.connect().catch((error) => error);
    expect(error.message).toContain("API key");
    expect(error.message).not.toContain("SECRET");
  });

  test("another provider's speech model isn't sent to OpenAI", () => {
    process.env.USE_ELEVENLABS_TTS = "YES";
    try {
      expect(() => initializeTtsModel()).toThrow("USE_ELEVENLABS_TTS");
      const own = new FakeTTS();
      expect(initializeTtsModel(own)).toBe(own);
    } finally {
      delete process.env.USE_ELEVENLABS_TTS;
    }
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

  describe("a call that's dialed", () => {
    beforeEach(() => {
      mockLiveKit.identity = "callee";
      mockLiveKit.dialed = [];
      mockLiveKit.deleted = [];
    });
    afterEach(() => {
      mockLiveKit.identity = "agent";
      mockLiveKit.dialError = undefined;
      delete process.env.LIVEKIT_SIP_OUTBOUND_TRUNK_ID;
    });
    const provider = (options = {}) =>
      new LiveKitProvider({
        url: "wss://x",
        apiKey: "k",
        apiSecret: "s",
        ...options,
      });
    const phone = (options = {}, providerOptions: object = { trunkId: "t" }) =>
      new PhoneConnector({
        phoneNumber: "+14155550100",
        provider: provider(providerOptions),
        dialIntervalS: 0,
        ...options,
      });

    test("goes through the trunk, and is hung up once", async () => {
      const connector = phone({ callerId: "+14155550199", ringTimeoutS: 10 });
      await connector.connect();
      const [trunkId, callTo, roomName, options, trunk] = mockLiveKit.dialed[0];
      expect([trunkId, callTo, trunk]).toEqual([
        "t",
        "+14155550100",
        undefined,
      ]);
      expect(options).toMatchObject({
        fromNumber: "+14155550199",
        participantIdentity: "callee",
        ringingTimeout: 10,
        maxCallDuration: 1800,
        waitUntilAnswered: true,
        media: { encryption: 0 },
      });
      await connector.disconnect();
      await connector.disconnect();
      expect(mockLiveKit.deleted).toEqual([roomName]);
    });

    test("can use a trunk that isn't set up on LiveKit", async () => {
      const connector = phone(
        {},
        { trunkUri: "sips:out@Trunk.example.com:5061", trunkUsername: "u" },
      );
      await connector.connect();
      expect(mockLiveKit.dialed[0][4]).toEqual({
        hostname: "trunk.example.com:5061",
        transport: 3,
        authUsername: "u",
        authPassword: "",
      });
      await connector.disconnect();
    });

    test("reaches a SIP address directly", async () => {
      const connector = new SIPConnector({
        sipUri: "sip:help@sip.example.com;transport=tcp",
        provider: provider(),
        transport: "tls",
      });
      await connector.connect();
      const [trunkId, callTo, , options, trunk] = mockLiveKit.dialed[0];
      expect([trunkId, callTo]).toEqual(["", "help"]);
      expect(options.fromNumber).toBe("deepeval");
      // The address decides first.
      expect(trunk.transport).toBe(2);
      await connector.disconnect();
    });

    test("says why it failed, and leaves no room behind", async () => {
      const failWith = async (metadata: object, message = "m") => {
        mockLiveKit.dialError = Object.assign(new Error(message), { metadata });
        return phone()
          .connect()
          .catch((error: Error) => error.message);
      };
      expect(await failWith({ sip_status_code: "486" })).toContain("busy");
      expect(
        await failWith({ sip_status_code: "500", sip_status: "Oops" }),
      ).toContain("Oops");
      expect(await failWith({}, "no such trunk")).toContain("no such trunk");
      expect(mockLiveKit.deleted).toHaveLength(3);
    });

    test("each copy dials into a room of its own", async () => {
      const first = phone();
      const second = first.clone();
      await first.connect();
      await second.connect();
      const [one, two] = mockLiveKit.dialed.map((call) => call[2]);
      expect(one).not.toBe(two);
      await first.disconnect();
      await second.disconnect();
    });

    test("ends once nobody has spoken for a while", async () => {
      const connector = phone({ silenceTimeoutS: 0.2 });
      await connector.connect();
      expect(connector.callEnded).toBe(false);
      await new Promise((done) => setTimeout(done, 400));
      expect(connector.callEnded).toBe(true);
      expect(connector.endReason).toContain("0.2s");
      expect(mockLiveKit.deleted).toHaveLength(1);
    });

    test("needs a number, a trunk and a provider that work", () => {
      expect(() => phone({ phoneNumber: "4155550100" })).toThrow("E.164");
      expect(() => phone({}, {})).toThrow("TRUNK_ID");
      expect(() => phone({}, { trunkUri: "nope" })).toThrow("SIP address");
      expect(() => phone({ provider: {} })).toThrow("Provider");
      expect(
        () => new SIPConnector({ sipUri: "nope", provider: provider() }),
      ).toThrow("SIP address");
      expect(
        () =>
          new SIPConnector({
            sipUri: "sip:a@b.c",
            provider: provider({ trunkId: "t" }),
          }),
      ).toThrow("trunk");
      process.env.LIVEKIT_SIP_OUTBOUND_TRUNK_ID = "env";
      expect(() => phone({}, {})).not.toThrow();
    });
  });

  describe("Twilio", () => {
    const PORT = 18923;
    const PATH = "/deepeval/twilio/stream";
    const realFetch = global.fetch;
    let requests: { path: string; body?: Record<string, string> }[];
    /** What Twilio says of a call, and what it does once one is placed. */
    let status: string;
    let answer: (twiml: string) => void;

    beforeEach(() => {
      requests = [];
      status = "ringing";
      answer = () => {};
      global.fetch = (async (url: string, { body }: { body?: any }) => {
        const path = url.split("/Accounts/AC1")[1];
        const fields = body && Object.fromEntries(body);
        requests.push({ path, body: fields });
        if (path === "/Calls.json") setTimeout(() => answer(fields.Twiml), 0);
        return new Response(JSON.stringify({ sid: "CA1", status }));
      }) as typeof fetch;
    });
    afterEach(() => {
      global.fetch = realFetch;
    });

    const phone = (options = {}, providerOptions = {}) =>
      new PhoneConnector({
        phoneNumber: "+14155550100",
        callerId: "+14155550199",
        dialIntervalS: 0,
        turnDetection: "eager",
        provider: new TwilioProvider({
          publicUrl: "https://tunnel.example",
          accountSid: "AC1",
          authToken: "token",
          host: "127.0.0.1",
          port: PORT,
          ...providerOptions,
        }),
        ...options,
      });
    /** Connect the way Twilio does. */
    const stream = (key: string) => {
      const socket = new WebSocket(`ws://127.0.0.1:${PORT}${PATH}`);
      socket.onopen = () =>
        socket.send(
          JSON.stringify({
            event: "start",
            start: {
              streamSid: "MZ1",
              customParameters: { deepeval_call: key },
            },
          }),
        );
      return socket;
    };
    const keyIn = (twiml: string) => /value="([^"]+)"/.exec(twiml)![1];

    test("phone audio survives the trip", () => {
      const samples = new Int16Array([0, 100, -100, 5000, -32768, 32767]);
      const there = encodeMulaw(samples);
      // From Python's `pcm16_to_ulaw`.
      expect(there.toString("hex")).toBe("fff272ab0080");
      expect(decodeMulaw(there)).toEqual(
        new Int16Array([0, 104, -104, 5116, -32124, 32124]),
      );
    });

    test("an answered call carries audio both ways, and is hung up", async () => {
      let socket!: WebSocket;
      const heard: string[] = [];
      answer = (twiml) => {
        expect(twiml).toContain(`url="wss://tunnel.example${PATH}"`);
        socket = stream(keyIn(twiml));
        socket.onmessage = ({ data }) => heard.push(data);
      };
      const connector = phone();
      await connector.connect();
      const turn = connector.exchangeTurn(toAudio(pcm(60)));
      await new Promise((done) => setTimeout(done, 120));
      const payload = encodeMulaw(sound(400)).toString("base64");
      socket.send(JSON.stringify({ event: "media", media: { payload } }));
      expect((await turn).audio?.duration).toBeCloseTo(0.4);
      expect(JSON.parse(heard[0])).toMatchObject({
        event: "media",
        streamSid: "MZ1",
      });
      socket.send(JSON.stringify({ event: "stop" }));
      await new Promise((done) => setTimeout(done, 30));
      expect(connector.callEnded).toBe(true);
      await connector.disconnect();
      expect(requests[0].body).toMatchObject({
        To: "+14155550100",
        From: "+14155550199",
        Timeout: "45",
      });
      expect(requests[requests.length - 1]).toEqual({
        path: "/Calls/CA1.json",
        body: { Status: "completed" },
      });
    });

    test("a stream of some other call is turned away", async () => {
      let isClosed = false;
      answer = () => {
        stream("guess").onclose = () => (isClosed = true);
      };
      await expect(phone({ connectTimeoutS: 0.5 }).connect()).rejects.toThrow(
        "didn't answer",
      );
      expect(isClosed).toBe(true);
    });

    test("says why a call didn't go through", async () => {
      status = "busy";
      await expect(phone().connect()).rejects.toThrow("busy");
    });

    test("needs a number to call from, credentials and a public address", () => {
      delete process.env.TWILIO_ACCOUNT_SID;
      expect(() => phone({ callerId: undefined })).toThrow("callerId");
      expect(() => phone({}, { accountSid: "" })).toThrow("TWILIO_ACCOUNT_SID");
      expect(() => phone({}, { publicUrl: "http://x.y" })).toThrow("https");
    });
  });

  describe("WebRTC", () => {
    const realFetch = global.fetch;
    let requests: any[];
    let response: () => Response;
    beforeEach(() => {
      requests = [];
      response = () => new Response("v=answer");
      global.fetch = (async (url: string, init: object) => {
        requests.push({ url, ...init });
        return response();
      }) as typeof fetch;
      mockWebRTC.sent = [];
    });
    afterEach(() => {
      global.fetch = realFetch;
    });
    const create = (options = {}) =>
      new WebRTCConnector({
        signalingUrl: "https://agent/offer",
        turnDetection: "eager",
        ...options,
      });
    const packet = (sequenceNumber: number, level: number, ms = 20) => ({
      header: { sequenceNumber },
      payload: Buffer.from(new Int16Array(48 * ms).fill(level).buffer),
    });

    test("carries a turn, and what the agent says it said", async () => {
      const connector = create({ headers: { "x-key": "v" } });
      await connector.connect();
      expect(requests[0]).toMatchObject({
        url: "https://agent/offer",
        body: "v=offer",
        headers: { "x-key": "v", "content-type": "application/sdp" },
      });
      const { peer } = mockWebRTC;
      expect(peer.options.iceServers[0].urls).toContain("stun:");
      const turn = connector.exchangeTurn(toAudio(pcm(60)));
      await new Promise((done) => setTimeout(done, 150));
      peer.channel.onmessage({ data: '{"text":" Hello. "}' });
      peer.say(packet(65535, 5000, 400));
      // The number starts over, and one that's late is dropped.
      peer.say(packet(0, 5000, 100));
      peer.say(packet(65534, 5000, 400));
      peer.say(packet(1, 0, 600));
      const reply = await turn;
      expect(reply.transcript).toBe("Hello.");
      expect(reply.audio?.duration).toBeCloseTo(0.5);
      const loud = mockWebRTC.sent.filter((samples) => samples[0] > 1000);
      expect(loud).toHaveLength(3);
      // The microphone stays on.
      expect(mockWebRTC.sent.length).toBeGreaterThan(loud.length);
      connector.sendText("hi");
      expect(peer.channel.send).toHaveBeenCalledWith("hi");
      await connector.disconnect();
      expect(() => connector.sendText("hi")).toThrow("data channel");
    });

    test("tells a lost connection from a hang-up", async () => {
      jest.spyOn(console, "error").mockImplementation(() => {});
      const lost = create();
      await lost.connect();
      mockWebRTC.peer.onState("failed");
      expect(lost.endReason).toContain("lost");
      await lost.disconnect();
      // Its text closing is the first sign, unless it's still talking.
      const hungUp = create();
      await hungUp.connect();
      mockWebRTC.peer.channel.onclose();
      const talking = setInterval(() => mockWebRTC.peer.say(packet(1, 0)), 50);
      await new Promise((done) => setTimeout(done, 1100));
      expect(hungUp.callEnded).toBe(false);
      clearInterval(talking);
      mockWebRTC.peer.channel.onclose();
      await new Promise((done) => setTimeout(done, 1100));
      expect(hungUp.callEnded).toBe(true);
      expect(hungUp.endReason).toBeUndefined();
      await hungUp.disconnect();
    });

    test("says why it couldn't connect", async () => {
      response = () => new Response("who are you", { status: 401 });
      await expect(create().connect()).rejects.toThrow("who are you");
      expect(() => create({ signalingUrl: "ftp://x" })).toThrow("signalingUrl");
      const headers = { key: "SECRET\n" };
      expect(() => create({ headers })).toThrow("'key' header");
      expect(() => create({ headers })).not.toThrow("SECRET");
    });

    test("reads the answers, addresses and text agents send", () => {
      expect(readAnswer("  v=0 x")).toBe("v=0 x");
      expect(readAnswer('{"sdp":"v=0"}')).toBe("v=0");
      expect(readAnswer('{"answer":{"sdp":"v=0"}}')).toBe("v=0");
      expect(() => readAnswer("<html>")).toThrow("no SDP answer");
      const candidate = { candidate: "c", sdpMid: "0", sdpMLineIndex: 0 };
      expect(readCandidate({ type: "candidate", ...candidate })).toEqual(
        candidate,
      );
      expect(readCandidate({ candidate })).toEqual(candidate);
      expect(readCandidate({ candidate: { candidate: "" } })).toBeUndefined();
      expect(readText(" hi ")).toBe("hi");
      expect(readText(Buffer.from('{"content":"hi"}'))).toBe("hi");
      expect(readText('{"other":1}')).toBeUndefined();
      expect(readText("[laughs]")).toBe("[laughs]");
    });
  });

  describe("Vapi", () => {
    const realFetch = global.fetch;
    afterEach(() => {
      global.fetch = realFetch;
      delete process.env.VAPI_API_KEY;
    });
    /** Answer the request that creates a call, and return what it was. */
    const answerWith = (body: object, status = 200) => {
      const requests: { url: string; headers: any; body: any }[] = [];
      global.fetch = (async (url: string, init: any) => {
        requests.push({ ...init, url, body: JSON.parse(init.body) });
        return new Response(JSON.stringify(body), { status });
      }) as typeof fetch;
      return requests;
    };
    const create = (options = {}) =>
      new VapiConnector({ assistantId: "a", apiKey: "k", ...options }) as any;
    const read = (connector: any, message: object) =>
      connector.decodeMessage(JSON.stringify(message));

    test("creates the call, and uses the rate it settles on", async () => {
      const requests = answerWith({
        transport: {
          websocketCallUrl: "wss://call",
          audioFormat: { format: "pcm_s16le", sampleRate: 16000 },
        },
      });
      const connector = create({ baseUrl: "https://proxy/" });
      expect(await connector.resolveUrl()).toBe("wss://call");
      expect(connector.receiveSampleRate).toBe(16000);
      expect(connector.sendSampleRate).toBe(16000);
      expect(requests[0].url).toBe("https://proxy/call");
      expect(requests[0].headers.authorization).toBe("Bearer k");
      expect(requests[0].body).toEqual({
        assistantId: "a",
        transport: {
          provider: "vapi.websocket",
          audioFormat: {
            format: "pcm_s16le",
            container: "raw",
            sampleRate: 24000,
          },
        },
      });
    });

    test("a narrowed clientMessages gets back the ones that are read", async () => {
      const requests = answerWith({
        transport: { websocketCallUrl: "wss://c" },
      });
      const send = async (assistantOverrides: object) => {
        await create({ assistantOverrides }).resolveUrl();
        return requests[requests.length - 1].body.assistantOverrides;
      };
      expect(await send({ firstMessage: "Hi" })).toEqual({
        firstMessage: "Hi",
      });
      expect(await send({ clientMessages: ["hang", "transcript"] })).toEqual({
        clientMessages: ["hang", "transcript", "speech-update"],
      });
    });

    test("says why there's no call", async () => {
      await expect(create({ apiKey: "" }).resolveUrl()).rejects.toThrow(
        "VAPI_API_KEY",
      );
      answerWith({ message: "no such assistant" }, 404);
      await expect(create().resolveUrl()).rejects.toThrow("no such assistant");
      answerWith({ id: "1" });
      await expect(create().resolveUrl()).rejects.toThrow("websocketCallUrl");
      const error = await create({ apiKey: "sk SECRET" })
        .resolveUrl()
        .catch((error: Error) => error);
      expect(error.message).not.toContain("SECRET");
    });

    test("reads its messages, in an envelope or not", () => {
      const connector = create();
      const transcript = {
        type: "transcript",
        role: "assistant",
        transcriptType: "final",
        transcript: " Hello. ",
      };
      expect(read(connector, transcript)).toEqual({
        transcriptSegment: "Hello.",
      });
      expect(read(connector, { message: transcript })).toEqual({
        transcriptSegment: "Hello.",
      });
      expect(read(connector, { ...transcript, role: "user" })).toEqual({
        providerTranscript: "Hello.",
      });
      expect(
        read(connector, { ...transcript, transcriptType: "partial" }),
      ).toBeUndefined();
      const stopped = { type: "speech-update", status: "stopped" };
      expect(read(connector, { ...stopped, role: "assistant" })).toEqual({
        turnComplete: true,
      });
      expect(read(connector, { ...stopped, role: "user" })).toBeUndefined();
      expect(read(connector, { type: "user-interrupted" })).toEqual({
        interrupted: true,
      });
      expect(connector.decodeMessage("junk")).toBeUndefined();
      expect(connector.decodeMessage(Buffer.from([1, 0]))).toEqual({
        audio: new Int16Array([1]),
      });
    });

    test("ends the call before it disconnects", async () => {
      const connector = create();
      const sent: string[] = [];
      connector.send = (message: string) => sent.push(message);
      await connector.disconnect();
      expect(sent).toEqual(['{"type":"end-call"}']);
    });
  });

  describe("Pipecat", () => {
    const create = (options = {}) =>
      new PipecatConnector({ url: "ws://x", ...options }) as any;
    const rtvi = (type: string, data?: object) =>
      encodeMessageFrame({ label: "rtvi-ai", type, data });

    test("frames are the ones the Python SDK sends, and are read back", () => {
      // What Python's `encode_audio_frame` makes of the same audio.
      expect(encodeAudioFrame(Buffer.from([1, 2]), 16000).toString("hex")).toBe(
        "12091a02010220807d2801",
      );
      expect(decodeFrame(encodeAudioFrame(Buffer.from([1, 2]), 16000))).toEqual(
        {
          kind: "audio",
          audio: Buffer.from([1, 2]),
          sampleRate: 16000,
          channels: 1,
        },
      );
      expect(decodeFrame(encodeMessageFrame({ a: "é" }))).toEqual({
        kind: "message",
        data: '{"a":"é"}',
      });
      // A field that isn't known, and has a number no `number` holds exactly.
      expect(
        decodeFrame(Buffer.from("120f30ffffffffffffffffff011a020102", "hex")),
      ).toMatchObject({ kind: "audio", audio: Buffer.from([1, 2]) });
      expect(decodeFrame(Buffer.alloc(0))).toBeUndefined();
      expect(() => decodeFrame(Buffer.from([0x12, 0x50, 1]))).toThrow("short");
      expect(() => decodeFrame(Buffer.alloc(20, 0xff))).toThrow();
    });

    test("announces itself, unless told not to", () => {
      const frame = decodeFrame(create().initialMessages()[0]) as any;
      expect(JSON.parse(frame.data)).toMatchObject({
        label: "rtvi-ai",
        type: "client-ready",
      });
      expect(create({ clientReady: false }).initialMessages()).toEqual([]);
    });

    test("audio goes out at the rate the pipeline listens at", async () => {
      const connector = create({ agentSampleRate: 8000 });
      await connector.resolveUrl();
      expect(
        decodeFrame(connector.encodeAudio(Buffer.from([1, 0]))),
      ).toMatchObject({ sampleRate: 8000 });
    });

    test("audio comes back at one rate, whatever the pipeline's is", () => {
      const connector = create();
      const samples = new Int16Array(320).fill(700);
      const heard = connector.decodeMessage(
        encodeAudioFrame(Buffer.from(samples.buffer), 16000),
      );
      expect(heard.audio).toEqual(new Int16Array(480).fill(700));
      // Each frame can also be a WAV of its own, in stereo here.
      const wav = encodeWav(new Int16Array([100, 300]), 24000, 2);
      expect(connector.decodeMessage(encodeAudioFrame(wav, 1)).audio).toEqual(
        new Int16Array([200]),
      );
    });

    test("only waits to be told a turn is over once it has been", () => {
      const connector = create();
      expect(connector.signalsTurnComplete).toBe(false);
      expect(connector.decodeMessage(rtvi("bot-stopped-speaking"))).toEqual({
        turnComplete: true,
      });
      expect(connector.signalsTurnComplete).toBe(true);
    });

    test("tells the agent's words from the caller's", () => {
      const connector = create();
      expect(
        connector.decodeMessage(rtvi("bot-transcription", { text: " Hi. " })),
      ).toEqual({ transcriptSegment: "Hi." });
      // Field 3 of a frame is a transcription, and field 1 is text.
      const frame = (field: number) =>
        Buffer.concat([
          Buffer.from([field * 8 + 2, 4, 0x1a, 2]),
          Buffer.from("yo"),
        ]);
      expect(connector.decodeMessage(frame(3))).toEqual({
        providerTranscript: "yo",
      });
      expect(connector.decodeMessage(frame(1))).toBeUndefined();
      expect(connector.decodeMessage(rtvi("bot-interrupted"))).toEqual({
        interrupted: true,
      });
      expect(connector.decodeMessage(rtvi("bot-llm-text"))).toBeUndefined();
      expect(connector.decodeMessage("text")).toBeUndefined();
    });
  });
});

test("a recording's folder can't leave the output folder", () => {
  expect(safeFolderName("../../etc")).not.toContain("/");
  expect(safeFolderName("..")).toBe("_");
  expect(safeFolderName("Ana's café 1")).toBe("Ana_s café 1");
});
