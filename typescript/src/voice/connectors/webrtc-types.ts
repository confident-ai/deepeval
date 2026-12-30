// The parts of `werift` and `opusscript` that are used, so that neither has to be
// installed to compile against deepeval.

export interface Track {
  kind: string;
  writeRtp(packet: unknown): void;
  onReceiveRtp: {
    subscribe(
      listener: (packet: {
        header: { sequenceNumber: number };
        payload: Buffer;
      }) => void,
    ): unknown;
  };
}
export interface DataChannel {
  readyState: string;
  onopen?: () => void;
  onclose?: () => void;
  onmessage?: (event: { data: string | Buffer }) => void;
  send(text: string): void;
}
export interface PeerConnection {
  connectionState: string;
  localDescription?: { sdp: string };
  connectionStateChange: {
    subscribe(listener: (state: string) => void): unknown;
  };
  ontrack?: (event: { track: Track }) => void;
  ondatachannel?: (event: { channel: DataChannel }) => void;
  addTransceiver(track: Track, options: { direction: "sendrecv" }): unknown;
  createDataChannel(label: string): DataChannel;
  createOffer(): Promise<any>;
  /** Also waits for the addresses it can be reached at. */
  setLocalDescription(description: any): Promise<unknown>;
  setRemoteDescription(description: {
    type: "answer";
    sdp: string;
  }): Promise<unknown>;
  addIceCandidate(candidate: IceCandidate): Promise<unknown>;
  close(): Promise<unknown>;
}
export interface IceCandidate {
  candidate: string;
  sdpMid?: string;
  sdpMLineIndex?: number;
}

export interface Werift {
  RTCPeerConnection: new (options: {
    iceServers: { urls: string }[];
    codecs: { audio: unknown[]; video: unknown[] };
  }) => PeerConnection;
  MediaStreamTrack: new (options: { kind: "audio" }) => Track;
  RtpPacket: new (header: unknown, payload: Buffer) => unknown;
  RtpHeader: new (options: {
    sequenceNumber: number;
    timestamp: number;
    payloadType: number;
    marker: boolean;
  }) => unknown;
  useOPUS(): unknown;
}

export interface OpusCodec {
  encode(pcm: Buffer, samples: number): Buffer;
  decode(packet: Buffer): Buffer;
  delete(): void;
}
export type Opus = new (sampleRate: number, channels: number) => OpusCodec;
