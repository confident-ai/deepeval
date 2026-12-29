export type OverlapBehavior = "yield" | "adaptive" | "insist";

export interface InterruptionBehaviorOptions {
  /**
   * How many of the agent's replies pass between interruptions. A pair is the
   * fewest and the most, to pick from each time. Defaults to `[2, 3]`.
   */
  every?: number | [fewest: number, most: number];
  /**
   * What the caller does when the agent goes on talking: back off right away,
   * hold on briefly, or keep going. Defaults to `adaptive`.
   */
  overlap?: OverlapBehavior;
}

export interface InterruptionBehavior {
  every: [fewest: number, most: number];
  overlap: OverlapBehavior;
}

export interface BackgroundNoiseOptions {
  /** A 16-bit WAV file, or a link to one. */
  audio: string;
  /** From 0 to 1. Defaults to 0.3. */
  volume?: number;
}

export type BackgroundNoise = Required<BackgroundNoiseOptions>;

const DEFAULT_EVERY: [number, number] = [2, 3];
const DEFAULT_VOLUME = 0.3;
const OVERLAP_PROSE: Record<OverlapBehavior, string> = {
  yield:
    "If you both end up talking at once, you back off and let the agent finish.",
  adaptive:
    "If you both end up talking at once, you hold on briefly and then back off.",
  insist:
    "If you both end up talking at once, you keep talking until the agent stops.",
};

function resolveInterruptions({
  every = DEFAULT_EVERY,
  overlap = "adaptive",
}: InterruptionBehaviorOptions): InterruptionBehavior {
  const [fewest, most] = Array.isArray(every) ? every : [every, every];
  if (!Number.isInteger(fewest) || !Number.isInteger(most) || fewest < 1)
    throw new Error(
      "'every' must be a whole number of the agent's replies of at least 1, or a pair of them.",
    );
  if (fewest > most)
    throw new Error("The first number of 'every' can't be the higher one.");
  if (!(overlap in OVERLAP_PROSE))
    throw new Error("'overlap' must be 'yield', 'adaptive' or 'insist'.");
  return { every: [fewest, most], overlap };
}

function resolveNoise({
  audio,
  volume = DEFAULT_VOLUME,
}: BackgroundNoiseOptions): BackgroundNoise {
  if (!audio) throw new Error("'backgroundNoise' needs an 'audio' file.");
  if (!(volume >= 0 && volume <= 1))
    throw new Error("The 'volume' of 'backgroundNoise' must be from 0 to 1.");
  return { audio, volume };
}

export interface PersonaOptions {
  characteristics: string;
  name?: string;
  metadata?: Record<string, any>;
  voice?: string;
  speaksFirst?: boolean;
  muted?: boolean;
  multilingualStt?: boolean;
  holdTimeout?: number;
  interruptionBehavior?: InterruptionBehaviorOptions;
  backgroundNoise?: BackgroundNoiseOptions;
}

/**
 * Who the simulated user is, as opposed to what they are trying to do.
 *
 * A persona pairs with a `ConversationalGolden`: the persona is *who* the user
 * is, while the golden's `scenario` and `expectedOutcome` are *what* they want.
 * Keep behavioral traits here and task instructions on the golden.
 *
 * Everything after `metadata` is for voice simulations, and text ones ignore it.
 */
export class Persona {
  name?: string;
  /**
   * The free-form persona prompt: demographics, personality, emotional arc,
   * speaking style — who the user is, never what they want. Successor to
   * `ConversationalGolden.userDescription`.
   */
  characteristics: string;
  /** Details the user can give when asked, such as an account number. */
  metadata?: Record<string, any>;
  /** The TTS model's name for the voice to speak with. */
  voice?: string;
  /** When false, the caller waits for the agent's greeting. */
  speaksFirst: boolean;
  /** The caller never says anything. */
  muted: boolean;
  /** Detect the agent's language in each reply, instead of assuming one. */
  multilingualStt: boolean;
  /** Seconds without the agent saying anything before the caller hangs up. */
  holdTimeout?: number;
  /** Has the caller talk over the agent. They never do without it. */
  interruptionBehavior?: InterruptionBehavior;
  /** What's heard behind the caller, such as a cafe or a car. */
  backgroundNoise?: BackgroundNoise;

  constructor(params: PersonaOptions) {
    if (params.holdTimeout !== undefined && !(params.holdTimeout > 0)) {
      throw new Error("'holdTimeout' must be greater than 0.");
    }
    this.characteristics = params.characteristics;
    this.name = params.name;
    this.metadata = params.metadata;
    this.voice = params.voice;
    this.speaksFirst = params.speaksFirst ?? true;
    this.muted = params.muted ?? false;
    this.multilingualStt = params.multilingualStt ?? false;
    this.holdTimeout = params.holdTimeout;
    this.interruptionBehavior =
      params.interruptionBehavior &&
      resolveInterruptions(params.interruptionBehavior);
    this.backgroundNoise =
      params.backgroundNoise && resolveNoise(params.backgroundNoise);
  }

  /** Who the user is, with their name and the details they can give. */
  describe(): string {
    return [
      this.name && `Name: ${this.name}`,
      this.characteristics.trim(),
      this.metadata &&
        Object.keys(this.metadata).length > 0 &&
        `Details:\n${JSON.stringify(this.metadata, null, 2)}`,
    ]
      .filter(Boolean)
      .join("\n\n");
  }

  /**
   * The persona as it appears in a simulator prompt. Delimited rather than
   * quoted, as `characteristics` can itself have quotes and several lines.
   */
  promptBlock(): string {
    const behavior = [
      ...(this.interruptionBehavior
        ? [
            "You sometimes cut in while the agent is still speaking.",
            OVERLAP_PROSE[this.interruptionBehavior.overlap],
          ]
        : []),
      !this.speaksFirst &&
        "You wait for the agent to speak first and never open the conversation yourself.",
    ].filter(Boolean);
    const sections = [this.describe(), behavior.join("\n")].filter(Boolean);
    return `<persona>\n${sections.join("\n\n")}\n</persona>`;
  }
}

/**
 * Reconcile the `persona` field with the deprecated `userDescription`.
 *
 * Both are kept in sync so `userDescription` keeps flowing to Confident AI and
 * through CSV/JSON datasets while `userDescription` is being retired.
 */
export function resolvePersona(
  persona?: Persona,
  userDescription?: string,
): { persona?: Persona; userDescription?: string } {
  if (persona == null) {
    // A file or the API can have null.
    if (userDescription == null) {
      return { persona: undefined, userDescription: undefined };
    }
    console.warn(
      "'userDescription' is deprecated and will be removed in a future release. Use 'persona: new Persona({ characteristics: ... })' instead.",
    );
    return {
      persona: new Persona({ characteristics: userDescription }),
      userDescription,
    };
  }
  if (userDescription != null && userDescription !== persona.characteristics) {
    throw new Error(
      "Pass either 'persona' or the deprecated 'userDescription', not both with conflicting text.",
    );
  }
  return { persona, userDescription: persona.characteristics };
}

/**
 * Dump a persona for file output, omitting defaults to keep rows small. The
 * names are Python's, so either SDK can load the file.
 */
export function serializePersona(
  persona?: Persona,
): Record<string, unknown> | null {
  if (!persona) return null;
  const fields: [string, unknown][] = [
    ["name", persona.name || undefined],
    ["characteristics", persona.characteristics],
    ["metadata", persona.metadata],
    ["speaks_first", persona.speaksFirst === false ? false : undefined],
    ["muted", persona.muted || undefined],
    ["voice", persona.voice],
    ["multilingual_stt", persona.multilingualStt || undefined],
    ["hold_timeout", persona.holdTimeout],
    ["interruption_behavior", persona.interruptionBehavior],
    ["background_noise", persona.backgroundNoise],
  ];
  return Object.fromEntries(
    fields.filter(([, value]) => value !== undefined && value !== null),
  );
}

/**
 * Build the `ConversationalGolden` persona field from one loaded row.
 *
 * Files written before personas existed only carry `userDescription`, which the
 * golden upgrades (with a deprecation warning) on construction.
 */
export function personaFromRecord(rawPersona: unknown): Persona | undefined {
  if (rawPersona instanceof Persona) return rawPersona;
  if (!rawPersona || typeof rawPersona !== "object") return undefined;
  const record = rawPersona as Record<string, any>;
  if (!record.characteristics) return undefined;
  // Python writes a field it has no value for as null.
  const read = (camel: string, snake: string = camel) =>
    record[camel] ?? record[snake] ?? undefined;
  return new Persona({
    characteristics: record.characteristics,
    name: read("name"),
    metadata: read("metadata"),
    voice: read("voice"),
    speaksFirst: read("speaksFirst", "speaks_first"),
    muted: read("muted"),
    multilingualStt: read("multilingualStt", "multilingual_stt"),
    holdTimeout: read("holdTimeout", "hold_timeout"),
    interruptionBehavior: read("interruptionBehavior", "interruption_behavior"),
    backgroundNoise: read("backgroundNoise", "background_noise"),
  });
}
