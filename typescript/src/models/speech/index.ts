import { getSettings } from "@/config/settings";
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

export function initializeTtsModel(
  model?: DeepEvalBaseTTS | string,
): DeepEvalBaseTTS {
  if (model instanceof DeepEvalBaseTTS) return model;
  return new OpenAITTSModel({
    model: model ?? getSettings().DEEPEVAL_TTS_MODEL,
  });
}

export function initializeSttModel(
  model?: DeepEvalBaseSTT | string,
): DeepEvalBaseSTT {
  if (model instanceof DeepEvalBaseSTT) return model;
  return new OpenAISTTModel({
    model: model ?? getSettings().DEEPEVAL_STT_MODEL,
  });
}
