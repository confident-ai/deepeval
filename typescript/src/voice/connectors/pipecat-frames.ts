// The part of Pipecat's `frames.proto` that a caller needs, which is small enough
// not to depend on a protobuf library for.
//
// https://github.com/pipecat-ai/pipecat/blob/main/src/pipecat/serializers/protobuf.py

const VARINT = 0;
const FIXED_64 = 1;
const LENGTH_DELIMITED = 2;
const FIXED_32 = 5;
const MAX_VARINT_BYTES = 10;

/** Which field of a `Frame` is set says what kind it is. */
const FRAME = {
  text: 1,
  audio: 2,
  transcription: 3,
  message: 4,
  interruption: 5,
};
const TEXT = 3;
const AUDIO = { audio: 3, sampleRate: 4, channels: 5 };
const MESSAGE_DATA = 1;

export type PipecatFrame =
  | { kind: "audio"; audio: Buffer; sampleRate?: number; channels?: number }
  | { kind: "text" | "transcription"; text: string }
  /** `data` is JSON. */
  | { kind: "message"; data: string }
  | { kind: "interruption" };

function varint(value: number): Buffer {
  const bytes: number[] = [];
  let rest = value;
  do {
    const byte = rest % 128;
    rest = Math.floor(rest / 128);
    bytes.push(rest > 0 ? byte + 128 : byte);
  } while (rest > 0);
  return Buffer.from(bytes);
}

const numberField = (field: number, value: number) =>
  Buffer.concat([varint(field * 8 + VARINT), varint(value)]);

const bytesField = (field: number, value: Buffer) =>
  Buffer.concat([
    varint(field * 8 + LENGTH_DELIMITED),
    varint(value.length),
    value,
  ]);

/** Mono audio, for the pipeline to hear. */
export function encodeAudioFrame(pcm: Buffer, sampleRate: number): Buffer {
  return bytesField(
    FRAME.audio,
    Buffer.concat([
      bytesField(AUDIO.audio, pcm),
      numberField(AUDIO.sampleRate, sampleRate),
      numberField(AUDIO.channels, 1),
    ]),
  );
}

/** A message in JSON, such as RTVI's. */
export function encodeMessageFrame(message: object): Buffer {
  const data = Buffer.from(JSON.stringify(message));
  return bytesField(FRAME.message, bytesField(MESSAGE_DATA, data));
}

/** Throws for bytes that aren't protobuf. */
function* readFields(
  bytes: Buffer,
): Generator<{ field: number; value: number | Buffer }> {
  let offset = 0;
  const readVarint = () => {
    let value = 0;
    for (let i = 0; i < MAX_VARINT_BYTES; i++) {
      if (offset >= bytes.length) break;
      const byte = bytes[offset++];
      value += (byte & 127) * 2 ** (7 * i);
      if (byte < 128) return value;
    }
    throw new Error("A number in the frame doesn't end.");
  };
  const readBytes = (length: number) => {
    const value = bytes.subarray(offset, offset + length);
    if (value.length < length) throw new Error("The frame is cut short.");
    offset += length;
    return value;
  };
  while (offset < bytes.length) {
    const key = readVarint();
    const field = Math.floor(key / 8);
    const wireType = key % 8;
    if (wireType === VARINT) yield { field, value: readVarint() };
    else if (wireType === LENGTH_DELIMITED)
      yield { field, value: readBytes(readVarint()) };
    else if (wireType === FIXED_64) yield { field, value: readBytes(8) };
    else if (wireType === FIXED_32) yield { field, value: readBytes(4) };
    else throw new Error(`The frame has an unknown wire type, ${wireType}.`);
  }
}

function readText(bytes: Buffer, wanted: number): string {
  let text = "";
  for (const { field, value } of readFields(bytes))
    if (field === wanted && typeof value !== "number") text = value.toString();
  return text;
}

function readAudio(bytes: Buffer): PipecatFrame {
  let audio: Buffer = Buffer.alloc(0);
  let sampleRate: number | undefined;
  let channels: number | undefined;
  for (const { field, value } of readFields(bytes)) {
    if (typeof value !== "number") {
      if (field === AUDIO.audio) audio = value;
    } else if (field === AUDIO.sampleRate) {
      sampleRate = value;
    } else if (field === AUDIO.channels) {
      channels = value;
    }
  }
  return { kind: "audio", audio, sampleRate, channels };
}

/**
 * `undefined` for a frame with nothing known in it. Throws for bytes that aren't
 * protobuf, which is what a pipeline with another serializer sends.
 */
export function decodeFrame(bytes: Buffer): PipecatFrame | undefined {
  for (const { field, value } of readFields(bytes)) {
    if (typeof value === "number") continue;
    switch (field) {
      case FRAME.audio:
        return readAudio(value);
      case FRAME.message:
        return { kind: "message", data: readText(value, MESSAGE_DATA) };
      case FRAME.transcription:
        return { kind: "transcription", text: readText(value, TEXT) };
      case FRAME.text:
        return { kind: "text", text: readText(value, TEXT) };
      case FRAME.interruption:
        return { kind: "interruption" };
    }
  }
  return undefined;
}
