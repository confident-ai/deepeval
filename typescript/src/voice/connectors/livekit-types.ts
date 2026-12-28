// The parts of `@livekit/rtc-node` and `livekit-server-sdk` that are used, so
// that neither has to be installed to compile against deepeval.

export interface AudioFrame {
  data: Int16Array;
}
export interface AudioSource {
  captureFrame(frame: any): Promise<void>;
  waitForPlayout(): Promise<void>;
  clearQueue?(): void;
  close(): Promise<void>;
}
export interface Track {
  kind?: number;
}
export interface TrackPublication {
  name?: string;
  track?: Track;
}
export interface Participant {
  identity: string;
  kind: number;
  attributes: Record<string, string>;
}
export interface RemoteParticipant extends Participant {
  trackPublications: Map<string, TrackPublication>;
}
export interface TextStreamReader {
  info: { attributes?: Record<string, string> };
  readAll(): Promise<string>;
}

export interface Room {
  remoteParticipants: Map<string, RemoteParticipant>;
  localParticipant?: {
    publishTrack(track: any, options: any): Promise<unknown>;
  };
  on(
    event: "trackSubscribed",
    listener: (
      track: Track,
      publication: TrackPublication,
      participant: Participant,
    ) => void,
  ): unknown;
  on(
    event: "participantDisconnected",
    listener: (participant: Participant) => void,
  ): unknown;
  on(event: "disconnected", listener: () => void): unknown;
  on(
    event: "participantAttributesChanged",
    listener: (
      changed: Record<string, string>,
      participant: Participant,
    ) => void,
  ): unknown;
  registerTextStreamHandler(
    topic: string,
    handler: (reader: TextStreamReader, sender: { identity: string }) => void,
  ): void;
  connect(
    url: string,
    token: string,
    options: { autoSubscribe: boolean; dynacast: boolean },
  ): Promise<void>;
  disconnect(): Promise<void>;
}

export interface Rtc {
  Room: new () => Room;
  AudioSource: new (sampleRate: number, channels: number) => AudioSource;
  AudioFrame: new (
    data: Int16Array,
    sampleRate: number,
    channels: number,
    samplesPerChannel: number,
  ) => AudioFrame;
  AudioStream: new (
    track: any,
    options: { sampleRate: number; numChannels: number },
  ) => ReadableStream<AudioFrame>;
  LocalAudioTrack: { createAudioTrack(name: string, source: any): unknown };
  TrackPublishOptions: new (options: { source: number }) => unknown;
  TrackSource: { SOURCE_MICROPHONE: number };
  TrackKind: { KIND_AUDIO: number };
  ParticipantKind: { AGENT: number };
}

export interface AccessToken {
  addGrant(grant: {
    roomJoin: boolean;
    room: string;
    canPublish: boolean;
    canSubscribe: boolean;
    canPublishData: boolean;
  }): void;
  roomConfig?: any;
  toJwt(): Promise<string>;
}
export interface Server {
  AccessToken: new (
    apiKey: string | undefined,
    apiSecret: string | undefined,
    options: { identity: string; name: string; ttl: number },
  ) => AccessToken;
  RoomConfiguration: new (options: { agents: any[] }) => unknown;
  RoomAgentDispatch: new (options: { agentName: string }) => unknown;
}
