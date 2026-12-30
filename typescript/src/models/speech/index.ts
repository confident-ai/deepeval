import { getSettings, readSetting } from "@/config/settings";
import { DeepEvalError } from "@/errors";
import { DeepEvalBaseSTT, DeepEvalBaseTTS } from "@/models/speech/base";
import { OpenAISTTModel, OpenAITTSModel } from "@/models/speech/openai";

export {
  DeepEvalBaseSTT,
  DeepEvalBaseTTS,
  type SynthesisResult,
  type TranscriptionResult,
} from "@/models/speech/base";
export {
  OpenAISTTModel,
  OpenAITTSModel,
  type OpenAISTTModelOptions,
  type OpenAITTSModelOptions,
} from "@/models/speech/openai";

/** Python's CLI can have saved another provider, whose model isn't OpenAI's. */
function assertOpenAI(family: "TTS" | "STT", option: string): void {
  for (const provider of ["ElevenLabs", "Cartesia", "Deepgram", "AssemblyAI"]) {
    const flag = `USE_${provider.toUpperCase()}_${family}`;
    if (/^(yes|true|1|on|y|t|enable|enabled)$/i.test(readSetting(flag) ?? ""))
      throw new DeepEvalError(
        `${flag} is set, but only OpenAI's speech models are built in here. Set '${option}' to a model of your own that extends DeepEvalBase${family}, or unset it.`,
      );
  }
}

export function initializeTtsModel(
  model?: DeepEvalBaseTTS | string,
): DeepEvalBaseTTS {
  // Not by its class, as there can be two copies of this package.
  if (model && typeof model === "object") return model;
  assertOpenAI("TTS", "ttsModel");
  return new OpenAITTSModel({
    model: model ?? getSettings().DEEPEVAL_TTS_MODEL,
  });
}

export function initializeSttModel(
  model?: DeepEvalBaseSTT | string,
): DeepEvalBaseSTT {
  if (model && typeof model === "object") return model;
  assertOpenAI("STT", "sttModel");
  return new OpenAISTTModel({
    model: model ?? getSettings().DEEPEVAL_STT_MODEL,
  });
}
