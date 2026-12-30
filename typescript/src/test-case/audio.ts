import * as fs from "node:fs";
import * as path from "node:path";
import { MLLMImage } from "@/test-case/mllm-image";

// Mirrors `Audio` in deepeval/test_case/llm_test_case.py.

const DEFAULT_MIME_TYPE = "audio/wav";
const DOWNLOAD_TIMEOUT_MS = 60_000;

const MIME_BY_EXTENSION: Record<string, string> = {
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".m4a": "audio/mp4",
  ".mp4": "audio/mp4",
  ".aac": "audio/aac",
  ".flac": "audio/flac",
  ".ogg": "audio/ogg",
  ".opus": "audio/opus",
  ".webm": "audio/webm",
  ".pcm": "audio/pcm",
};

export interface AudioMetadata {
  /** In Hz, such as `24000`. */
  sampleRate?: number;
  /** A container or codec label, such as `"wav"`. */
  encoding?: string;
  /** In seconds. */
  duration?: number;
  /** Seconds from the start of the call to the first frame. */
  startTime?: number;
}

export interface AudioParams extends AudioMetadata {
  /** A local file path or an `http(s)://` URL. */
  url?: string;
  /** Set for you from a local file or raw bytes. */
  dataBase64?: string;
  /** Guessed from a `url`'s extension, and required for raw bytes. */
  mimeType?: string;
}

/**
 * A complete piece of audio on a test case. Not the browser's global `Audio`,
 * so it always has to be imported.
 */
export class Audio {
  url?: string;
  dataBase64?: string;
  mimeType: string;
  sampleRate?: number;
  encoding?: string;
  duration?: number;
  startTime?: number;
  /** Whether `url` is a local file. Unset when built from bytes. */
  readonly local?: boolean;
  /** The `url`'s file name. Unset when built from bytes. */
  readonly filename?: string;

  constructor(params: AudioParams) {
    this.url = params.url;
    this.dataBase64 = params.dataBase64;
    this.sampleRate = params.sampleRate;
    this.encoding = params.encoding;
    this.duration = params.duration;
    this.startTime = params.startTime;

    if (this.startTime != null && this.startTime < 0) {
      throw new Error("'startTime' must be greater than or equal to 0.");
    }
    if (this.duration != null && this.duration < 0) {
      throw new Error("'duration' must be greater than or equal to 0.");
    }

    if (params.dataBase64 != null) {
      if (!params.dataBase64) throw new Error("The audio is empty.");
      if (!params.mimeType) {
        throw new Error("'mimeType' is required for raw audio bytes.");
      }
      this.mimeType = params.mimeType;
      return;
    }
    if (!params.url) {
      throw new Error(
        "You must provide either a 'url' or both 'dataBase64' and 'mimeType' to create an Audio.",
      );
    }

    this.local = MLLMImage.isLocalPath(params.url);
    if (this.local) {
      const file = MLLMImage.processUrl(params.url);
      this.filename = path.basename(file);
      this.dataBase64 = fs.readFileSync(file).toString("base64");
    } else if (/^https?:\/\//.test(params.url)) {
      this.filename = path.basename(new URL(params.url).pathname);
    } else {
      throw new Error(
        `Audio file not found: ${params.url}. Pass the path of an existing file, or a URL that starts with http:// or https://.`,
      );
    }
    this.mimeType =
      params.mimeType ??
      MIME_BY_EXTENSION[path.extname(this.filename).toLowerCase()] ??
      DEFAULT_MIME_TYPE;
  }

  static fromBytes(
    bytes: Uint8Array,
    options: AudioMetadata & { mimeType: string },
  ): Audio {
    return new Audio({
      ...options,
      dataBase64: Buffer.from(bytes).toString("base64"),
    });
  }

  /** The raw bytes. A remote `url` is downloaded once, on first use. */
  async getBytes(): Promise<Buffer> {
    if (this.dataBase64 == null) {
      const response = await fetch(this.url as string, {
        signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
      });
      if (!response.ok) {
        throw new Error(
          `Could not download the audio at ${this.url}: ${response.status} ${response.statusText}`,
        );
      }
      const bytes = Buffer.from(await response.arrayBuffer());
      this.dataBase64 = bytes.toString("base64");
      return bytes;
    }
    return Buffer.from(this.dataBase64, "base64");
  }

  toString(): string {
    const rate = this.sampleRate ? `, ${this.sampleRate}Hz` : "";
    return `Audio(${this.filename || this.url || "bytes"}, ${this.mimeType}${rate})`;
  }
}
