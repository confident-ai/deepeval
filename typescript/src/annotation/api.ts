import type { IngestionTask } from "@/confident/ingestion";
import type { UserReference } from "@/confident/v2";

export enum AnnotationType {
  THUMBS_RATING = "THUMBS_RATING",
  FIVE_STAR_RATING = "FIVE_STAR_RATING",
}

/** The kind of annotation, which decides what its `value` holds. */
export const AnnotationFieldType = {
  TEXT: "TEXT",
  /** A whole number. */
  NUMBER: "NUMBER",
  FLOAT: "FLOAT",
  BOOLEAN: "BOOLEAN",
  /** One option, as a string. */
  CHOICE: "CHOICE",
  /** A list of options. */
  MULTIPLE_CHOICE: "MULTIPLE_CHOICE",
  /** From 1 to 5. */
  FIVE_STAR_RATING: "FIVE_STAR_RATING",
  /** `true` for thumbs up. */
  THUMBS_RATING: "THUMBS_RATING",
} as const;
export type AnnotationFieldType =
  (typeof AnnotationFieldType)[keyof typeof AnnotationFieldType];

export type AnnotationValue = boolean | number | string | string[];

export interface APIAnnotation {
  /**
   * The older way to give a `fieldType` and `value`: 0 or 1 for a thumbs
   * rating, or 1 to 5 for a five-star one.
   */
  rating?: number;
  /** How `rating` is read. Defaults to a thumbs rating. */
  type?: AnnotationType;
  /** Defaults to a thumbs rating. */
  fieldType?: AnnotationFieldType;
  value?: AnnotationValue;
  /** What the annotation records, such as `"Helpfulness"`. */
  name?: string;
  /** Set exactly one of the trace, span or thread. */
  traceUuid?: string;
  spanUuid?: string;
  threadId?: string;
  expectedOutput?: string;
  expectedOutcome?: string;
  explanation?: string;
  /** The end user who gave the feedback, when it isn't from your team. */
  userId?: string;
}

export interface Annotation {
  id: string;
  fieldType: AnnotationFieldType;
  value: AnnotationValue | null;
  name: string | null;
  explanation: string | null;
  expectedOutcome: string | null;
  expectedOutput: string | null;
  createdAt: string;
  user: UserReference | null;
  traceUuid: string | null;
  spanUuid: string | null;
  threadId: string | null;
  testCaseId: string | null;
}

export interface AnnotationList {
  annotations: Annotation[];
  totalAnnotations: number;
  page: number;
  pageSize: number;
}

/** What a queue mainly holds, though any queue can hold a mix. */
export const AnnotationQueueType = {
  TRACE: "TRACE",
  SPAN: "SPAN",
  THREAD: "THREAD",
  GOLDEN: "GOLDEN",
  TEST_CASE: "TEST_CASE",
} as const;
export type AnnotationQueueType =
  (typeof AnnotationQueueType)[keyof typeof AnnotationQueueType];

export const QueueItemStatus = {
  /** Not started yet. */
  IN_PROGRESS: "IN_PROGRESS",
  /** Autosaved but not submitted. */
  DRAFT: "DRAFT",
  /** Set aside by a reviewer to come back to. */
  DEFERRED: "DEFERRED",
  COMPLETED: "COMPLETED",
} as const;
export type QueueItemStatus =
  (typeof QueueItemStatus)[keyof typeof QueueItemStatus];

export interface AnnotationQueueSummary {
  id: string;
  name: string;
  type: AnnotationQueueType | null;
  createdAt: string;
  updatedAt: string;
  formId: string | null;
  tags: string[];
  totalItems: number;
  completedItems: number;
  pendingItems: number;
  completionPercentage: number;
}

export interface AnnotationQueue extends AnnotationQueueSummary {
  assignedItems: number;
  assignmentBreakdown: Record<string, unknown>;
}

export interface AnnotationQueueList {
  annotationQueues: AnnotationQueueSummary[];
  totalAnnotationQueues: number;
  page: number;
  pageSize: number;
}

export interface AnnotationQueueItem {
  id: string;
  traceUuid: string | null;
  spanUuid: string | null;
  threadId: string | null;
  testCaseId: string | null;
  testRunId: string | null;
  addedAt: string;
  status: QueueItemStatus;
  assignedToEmail: string | null;
}

export interface AnnotationQueueItemList {
  items: AnnotationQueueItem[];
  totalAnnotationQueueItems: number;
  page: number;
  pageSize: number;
}

/** One rating left on a queue item. */
export interface QueueAnnotation {
  /** `true` or `false` for a thumbs rating, or 1 to 5 for a five-star one. */
  value: boolean | number;
  /** Defaults to a thumbs rating. */
  fieldType?: `${AnnotationType}`;
  /** On a queue with a form, the label of the rating's field. */
  name?: string;
  explanation?: string;
  /** Only for a trace or span. */
  expectedOutput?: string;
  /** Only for a thread. */
  expectedOutcome?: string;
}

/** An answer to one question of a queue's form. */
export interface FormResponse {
  /** The question, exactly as the form spells it. */
  label: string;
  value?: unknown;
}

/** Everything to record on one queue item. */
export interface QueueItemWork {
  /** One rating for each criterion. */
  annotations?: QueueAnnotation[];
  /** Needs an `annotatorEmail`. */
  formResponses?: FormResponse[];
  /** Who it's credited to. The platform only shows it when this is set. */
  annotatorEmail?: string;
  /** Flag the item for a second opinion. */
  flagged?: boolean;
  /** Defaults to true. */
  markAsCompleted?: boolean;
}

export interface QueueItemAnnotation extends QueueItemWork {
  queueItemId: string;
}

export interface AnnotateQueueItemResult {
  annotationIds: string[];
  formResponseIds: string[];
}

export interface BatchAnnotateItemResult extends AnnotateQueueItemResult {
  queueItemId: string;
  success: boolean;
  error: string | null;
}

export interface QueueIngestionTask extends IngestionTask {
  annotationQueueId: string;
  maxItems: number | null;
}
