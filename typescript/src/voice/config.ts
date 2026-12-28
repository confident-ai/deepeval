import { DeepEvalError } from "@/errors";
import {
  initializeSttModel,
  initializeTtsModel,
  type DeepEvalBaseSTT,
  type DeepEvalBaseTTS,
} from "@/models/speech";
import { BaseVoiceConnector } from "@/voice/connectors/base";
import { resolveOutputDir } from "@/voice/output";

export interface VoiceConfigOptions {
  /**
   * How to reach your agent. Each call gets a copy, so pass a function that
   * makes one if yours can't be copied.
   */
  connector: BaseVoiceConnector | (() => BaseVoiceConnector);
  /** What the caller speaks with. A name is an OpenAI model's. */
  ttsModel?: DeepEvalBaseTTS | string;
  /** What the agent's replies are transcribed with. A name is an OpenAI model's. */
  sttModel?: DeepEvalBaseSTT | string;
  /**
   * Where to save the audio, or `null` not to. Defaults to
   * `DEEPEVAL_VOICE_FOLDER`, then `.deepeval-voice-simulations`.
   */
  outputDir?: string | null;
  /** Also save each conversation as one file. Defaults to true. */
  combineAudioFiles?: boolean;
  /**
   * Put a recording of the whole call on each test case, in stereo: the caller on
   * the left, and the agent on the right.
   */
  recordCall?: boolean;
}

/** Makes a `ConversationSimulator` talk to a voice agent. */
export class VoiceConfig {
  readonly connector: VoiceConfigOptions["connector"];
  readonly ttsModel: DeepEvalBaseTTS;
  readonly sttModel: DeepEvalBaseSTT;
  readonly outputDir: string | null;
  readonly combineAudioFiles: boolean;
  readonly recordCall: boolean;

  constructor(options: VoiceConfigOptions) {
    const { connector } = options;
    // A function can only be checked by calling it, which is for each call.
    this.connector =
      typeof connector === "function" ? connector : assertConnector(connector);
    this.ttsModel = initializeTtsModel(options.ttsModel);
    this.sttModel = initializeSttModel(options.sttModel);
    this.outputDir = resolveOutputDir(options.outputDir);
    this.combineAudioFiles = options.combineAudioFiles ?? true;
    this.recordCall = options.recordCall ?? false;
  }

  /** The connector for one call. */
  makeConnector(): BaseVoiceConnector {
    return typeof this.connector === "function"
      ? assertConnector(this.connector())
      : this.connector.clone();
  }

  /** Throws when `count` calls at once would end up in the same one. */
  assertParallelCalls(count: number): void {
    if (
      count > 1 &&
      typeof this.connector !== "function" &&
      !this.connector.supportsParallelCalls
    )
      throw new DeepEvalError(
        `This ${this.connector.constructor.name} is tied to one room, which ${count} calls at once would all join. Pass a function that makes a new connector, or set 'maxConcurrent' to 1.`,
      );
  }
}

function assertConnector(connector: unknown): BaseVoiceConnector {
  if (connector instanceof BaseVoiceConnector) return connector;
  throw new DeepEvalError(
    "'connector' must be a LiveKitConnector, ElevenLabsConnector, WebSocketConnector, CallbackVoiceConnector, or your own BaseVoiceConnector.",
  );
}
