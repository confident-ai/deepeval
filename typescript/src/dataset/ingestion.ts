// The settings of dataset ingestion tasks, and how the API spells them.

import {
  assignmentConfigFrom,
  assignmentFields,
  type IngestionDataModel,
  type IngestionTask,
  type IngestionTaskSettings,
} from "@/confident/ingestion";

export const GoldenField = {
  INPUT: "input",
  ACTUAL_OUTPUT: "actualOutput",
  EXPECTED_OUTPUT: "expectedOutput",
  RETRIEVAL_CONTEXT: "retrievalContext",
  CONTEXT: "context",
  TOOLS_CALLED: "toolsCalled",
  EXPECTED_TOOLS: "expectedTools",
  TURNS: "turns",
  /** Generated alongside a multi-turn golden's `scenario`. */
  USER_DESCRIPTION: "userDescription",
} as const;
export type GoldenField = (typeof GoldenField)[keyof typeof GoldenField];

const OVERLAPS = ["yield", "adaptive", "insist"] as const;

/** When the simulated user talks over the agent. */
export interface InterruptionBehavior {
  /**
   * How many agent turns pass between interruptions, or the fewest and most to
   * pick from each time.
   */
  every: number | [fewest: number, most: number];
  /** Who gives way when both talk at once. Defaults to `adaptive`. */
  overlap?: (typeof OVERLAPS)[number];
}

/** What every golden a task creates starts with. */
export interface GoldenConfig {
  tags?: string[];
  /** Merged into each golden's `additionalMetadata`. */
  metadata?: Record<string, unknown> | null;
  userDescription?: string | null;
  /** A persona on the platform, whose text replaces `userDescription`. */
  personaId?: string | null;
  /** A journey on the platform. */
  journeyId?: string | null;
  interruption?: InterruptionBehavior | null;
}

/** The transformers that reshape collected data before it becomes a golden. */
export interface TransformerConfig {
  inputId?: string | null;
  outputId?: string | null;
  turnsId?: string | null;
}

export interface DatasetIngestionTaskSettings extends IngestionTaskSettings {
  /** The most goldens the task will ever create. */
  maxGoldens?: number | null;
  /**
   * Exactly the fields to fill in from each collected item. A new task fills
   * in `input` and `turns` unless you say otherwise.
   */
  include?: GoldenField[];
  goldenConfig?: GoldenConfig;
  transformerConfig?: TransformerConfig;
}

export interface CreateDatasetIngestionTaskParams
  extends DatasetIngestionTaskSettings {
  /** Unique within the dataset. */
  name: string;
  /** `THREAD` fills multi-turn datasets, and `SPAN` single-turn ones. */
  dataModel: IngestionDataModel;
}

export interface DatasetIngestionTask extends IngestionTask {
  maxGoldens: number | null;
  include: GoldenField[];
  goldenConfig: GoldenConfig;
  transformerConfig: TransformerConfig;
}

const includeFlag = (field: GoldenField) =>
  `include${field[0].toUpperCase()}${field.slice(1)}`;

function interruptionFields(interruption?: InterruptionBehavior | null) {
  if (interruption === undefined) return {};
  if (interruption === null) {
    return {
      interruptionMinTurns: null,
      interruptionMaxTurns: null,
      interruptionOverlap: null,
    };
  }
  const { every, overlap = "adaptive" } = interruption;
  const [fewest, most] = Array.isArray(every) ? every : [every, every];
  if (
    !Number.isInteger(fewest) ||
    !Number.isInteger(most) ||
    fewest < 1 ||
    fewest > most
  ) {
    throw new Error(
      `Invalid interruption cadence ${JSON.stringify(every)}. Expected a whole number of agent turns of at least 1, or a [fewest, most] pair of them.`,
    );
  }
  if (!OVERLAPS.includes(overlap)) {
    throw new Error(
      `Invalid overlap '${overlap}'. Expected one of: ${OVERLAPS.join(", ")}.`,
    );
  }
  return {
    interruptionMinTurns: fewest,
    interruptionMaxTurns: most,
    interruptionOverlap: overlap.toUpperCase(),
  };
}

/** A request body. What's `undefined` isn't sent, so the API leaves it as is. */
export function ingestionTaskBody(
  settings: Partial<CreateDatasetIngestionTaskParams>,
): Record<string, unknown> {
  const {
    include,
    goldenConfig,
    transformerConfig,
    assignmentConfig,
    ...fields
  } = settings;
  const { interruption, ...golden } = goldenConfig ?? {};
  const unknown = include?.find(
    (field) => !Object.values(GoldenField).includes(field),
  );
  if (unknown)
    throw new Error(`'${unknown}' is not a golden field to include.`);
  return {
    ...fields,
    // Every flag is sent, so the list is all that's filled in.
    ...(include
      ? Object.fromEntries(
          Object.values(GoldenField).map((field) => [
            includeFlag(field),
            include.includes(field),
          ]),
        )
      : {}),
    ...golden,
    ...interruptionFields(interruption),
    inputTransformerId: transformerConfig?.inputId,
    outputTransformerId: transformerConfig?.outputId,
    turnsTransformerId: transformerConfig?.turnsId,
    ...assignmentFields(assignmentConfig),
  };
}

export function ingestionTaskFrom(
  data: Record<string, any>,
): DatasetIngestionTask {
  const fewest = data.interruptionMinTurns ?? data.interruptionMaxTurns;
  const most = data.interruptionMaxTurns ?? fewest;
  return {
    id: data.id,
    name: data.name,
    description: data.description,
    enabled: data.enabled,
    sampleRate: data.sampleRate,
    dataModel: data.dataModel,
    filters: data.filters,
    spanType: data.spanType,
    maxGoldens: data.maxGoldens,
    include: Object.values(GoldenField).filter(
      (field) => data[includeFlag(field)],
    ),
    goldenConfig: {
      tags: data.tags,
      metadata: data.metadata,
      userDescription: data.userDescription,
      personaId: data.personaId,
      journeyId: data.journeyId,
      interruption:
        fewest == null
          ? null
          : {
              every: [fewest, most],
              overlap: (data.interruptionOverlap ?? "ADAPTIVE").toLowerCase(),
            },
    },
    transformerConfig: {
      inputId: data.inputTransformerId,
      outputId: data.outputTransformerId,
      turnsId: data.turnsTransformerId,
    },
    assignmentConfig: assignmentConfigFrom(data),
    reviewers: data.reviewers ?? [],
    createdAt: data.createdAt,
    updatedAt: data.updatedAt,
  };
}
