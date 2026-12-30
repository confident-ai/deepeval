import { createServer, type Server } from "node:http";
import { DeepEvalError } from "@/errors";
import { importOptional } from "@/models/utils";

const STREAM_PATH = "/deepeval/twilio/stream";
/** What says which call a stream is of. */
const CALL_KEY = "deepeval_call";
const START_TIMEOUT_MS = 10_000;
const MAX_MESSAGE_BYTES = 1024 * 1024;

/** The audio of one call, once Twilio has connected to us with it. */
export interface MediaStream {
  socket: WebSocket;
  streamSid: string;
}

// The part of `ws` that's used, so that it doesn't have to be installed to
// compile against deepeval.
interface SocketServer {
  on(event: "connection", listener: (socket: WebSocket) => void): void;
  close(): void;
  clients: Set<{ terminate(): void }>;
}
type SocketServerClass = new (options: {
  server: Server;
  path: string;
  maxPayload: number;
}) => SocketServer;

/** Where Twilio sends the audio of calls. Calls on the same port share one. */
export class TwilioMediaServer {
  private static readonly running = new Map<string, TwilioMediaServer>();

  private readonly waiting = new Map<string, (stream: MediaStream) => void>();
  private started?: Promise<{ http: Server; sockets: SocketServer }>;
  private calls = 0;

  private constructor(
    private readonly host: string,
    private readonly port: number,
  ) {}

  static at(host: string, port: number): TwilioMediaServer {
    const address = `${host}:${port}`;
    const server = this.running.get(address) ?? new this(host, port);
    this.running.set(address, server);
    return server;
  }

  /** Has to be followed by {@link release}, unless it fails. */
  async acquire(): Promise<void> {
    this.calls++;
    this.started ??= this.start();
    try {
      await this.started;
    } catch (error) {
      this.calls--;
      this.started = undefined;
      throw error;
    }
  }

  async release(): Promise<void> {
    this.calls--;
    if (this.calls > 0 || !this.started) return;
    const { started } = this;
    this.started = undefined;
    const { http, sockets } = await started;
    for (const client of sockets.clients) client.terminate();
    sockets.close();
    await new Promise((resolve) => {
      http.close(resolve);
      http.closeAllConnections();
    });
  }

  /** The stream of the call with this key, whenever it comes. */
  expect(key: string): Promise<MediaStream> {
    return new Promise((resolve) => this.waiting.set(key, resolve));
  }

  forget(key: string): void {
    this.waiting.delete(key);
  }

  private async start() {
    const { WebSocketServer }: { WebSocketServer: SocketServerClass } =
      await importOptional("ws", "TwilioProvider");
    const http = createServer((_request, response) => {
      response.statusCode = 404;
      response.end();
    });
    const sockets = new WebSocketServer({
      server: http,
      path: STREAM_PATH,
      maxPayload: MAX_MESSAGE_BYTES,
    });
    sockets.on("connection", (socket) => this.receive(socket));
    // `ws` passes on the server's errors, and one with no listener is thrown.
    (sockets as any).on("error", () => {});
    await new Promise<void>((resolve, reject) => {
      http.once("error", (error) =>
        reject(
          new DeepEvalError(
            `Couldn't listen on ${this.host}:${this.port} for Twilio: ${error.message}`,
          ),
        ),
      );
      http.listen(this.port, this.host, resolve);
    });
    return { http, sockets };
  }

  /** Anyone can connect, so a stream has to name a call that's waiting for it. */
  private receive(socket: WebSocket): void {
    const timer = setTimeout(() => socket.close(), START_TIMEOUT_MS);
    socket.onclose = () => clearTimeout(timer);
    socket.onerror = () => {};
    socket.onmessage = ({ data }) => {
      let message: any;
      try {
        message = JSON.parse(String(data));
      } catch {
        socket.close();
        return;
      }
      if (message?.event !== "start") return;
      clearTimeout(timer);
      const key = message.start?.customParameters?.[CALL_KEY];
      const resolve = this.waiting.get(key);
      if (!resolve) {
        socket.close();
        return;
      }
      this.waiting.delete(key);
      socket.onmessage = null;
      resolve({ socket, streamSid: message.start.streamSid });
    };
  }
}

export function streamUrlFor(publicUrl: string): string {
  let url: URL | undefined;
  try {
    url = new URL(publicUrl);
  } catch {
    // Reported below.
  }
  if (!url || !["https:", "wss:"].includes(url.protocol))
    throw new DeepEvalError(
      `'${publicUrl}' isn't a public https:// or wss:// address. Twilio streams the audio of its calls to it, so open TwilioProvider's 'port' to the internet with a tunnel such as ngrok, and set 'publicUrl' to the tunnel's address.`,
    );
  return `wss://${url.host}${url.pathname.replace(/\/+$/, "")}${STREAM_PATH}`;
}

/** What Twilio does with a call that's answered: stream it here. */
export function streamInstructions(streamUrl: string, key: string): string {
  const url = streamUrl.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
  return `<Response><Connect><Stream url="${url}"><Parameter name="${CALL_KEY}" value="${key}"/></Stream></Connect></Response>`;
}
