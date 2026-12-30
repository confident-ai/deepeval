import { DeepEvalError } from "@/errors";
import { openWebSocket, parseObject } from "@/voice/connectors/websocket";
import type { IceCandidate } from "@/voice/connectors/webrtc-types";

/** How the two sides of a WebRTC call find each other. */
export interface Signaling {
  /** Send our offer, and return the agent's answer. */
  exchange(offer: string): Promise<string>;
  /** Addresses of the agent that come apart from its answer, now or later. */
  onCandidate(listener: (candidate: IceCandidate) => void): void;
  close(): void;
}

export function createSignaling(
  url: string,
  headers: Record<string, string> | undefined,
): Signaling {
  return /^https?:/i.test(url)
    ? new HttpSignaling(url, headers)
    : new WebSocketSignaling(url, headers);
}

export function assertSignalingUrl(url: string): void {
  if (!/^(https?|wss?):\/\//i.test(url ?? ""))
    throw new DeepEvalError(
      `WebRTCConnector needs a 'signalingUrl', which is http(s):// for an endpoint that answers an SDP offer, or ws(s):// for one that exchanges messages. It got '${url}'.`,
    );
}

/** The offer is posted, and the response is the answer. */
class HttpSignaling implements Signaling {
  private readonly request = new AbortController();

  constructor(
    private readonly url: string,
    private readonly headers?: Record<string, string>,
  ) {}

  async exchange(offer: string): Promise<string> {
    const response = await fetch(this.url, {
      method: "POST",
      headers: {
        ...this.headers,
        "content-type": "application/sdp",
        accept: "application/sdp, application/json",
      },
      body: offer,
      signal: this.request.signal,
    });
    const body = await response.text();
    if (!response.ok)
      throw new DeepEvalError(
        `The signaling endpoint turned the offer down (${response.status}): ${body.slice(0, 200)}`,
      );
    return readAnswer(body);
  }

  onCandidate(): void {}

  close(): void {
    this.request.abort();
  }
}

/** The offer, the answer and the agent's addresses are messages in JSON. */
class WebSocketSignaling implements Signaling {
  private socket?: WebSocket;
  private readonly early: IceCandidate[] = [];
  private listener?: (candidate: IceCandidate) => void;

  constructor(
    private readonly url: string,
    private readonly headers?: Record<string, string>,
  ) {}

  exchange(offer: string): Promise<string> {
    const socket = openWebSocket(this.url, this.headers, "WebRTCConnector");
    this.socket = socket;
    return new Promise((resolve, reject) => {
      const fail = () =>
        reject(
          new DeepEvalError(
            "The signaling connection closed before the agent answered.",
          ),
        );
      socket.onopen = () =>
        socket.send(JSON.stringify({ type: "offer", sdp: offer }));
      socket.onerror = fail;
      socket.onclose = fail;
      socket.onmessage = ({ data }) => {
        const message =
          typeof data === "string" ? parseObject(data) : undefined;
        if (message?.type === "answer" && typeof message.sdp === "string")
          resolve(message.sdp);
        if (message?.type !== "candidate") return;
        const candidate = readCandidate(message);
        if (!candidate) return;
        if (this.listener) this.listener(candidate);
        else this.early.push(candidate);
      };
    });
  }

  onCandidate(listener: (candidate: IceCandidate) => void): void {
    this.listener = listener;
    this.early.splice(0).forEach(listener);
  }

  close(): void {
    this.socket?.close();
  }
}

/** As it is, or in JSON as `sdp` or `answer.sdp`. */
export function readAnswer(body: string): string {
  const text = body.trimStart();
  if (text.startsWith("v=")) return text;
  const message = parseObject(text);
  const sdp = message?.answer?.sdp ?? message?.sdp;
  if (typeof sdp === "string" && sdp.trimStart().startsWith("v=")) return sdp;
  throw new DeepEvalError(
    "The signaling endpoint returned no SDP answer. It has to be the SDP itself, or JSON with it as `sdp`.",
  );
}

/** The candidate can be an object of its own, or be spread over the message. */
export function readCandidate(
  message: Record<string, any>,
): IceCandidate | undefined {
  const candidate =
    message.candidate && typeof message.candidate === "object"
      ? message.candidate
      : message;
  return typeof candidate.candidate === "string" && candidate.candidate
    ? {
        candidate: candidate.candidate,
        sdpMid: candidate.sdpMid ?? undefined,
        sdpMLineIndex: candidate.sdpMLineIndex ?? undefined,
      }
    : undefined;
}
