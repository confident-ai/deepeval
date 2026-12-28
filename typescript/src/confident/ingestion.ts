// What dataset and annotation queue ingestion tasks have in common.

import type { UserReference } from "@/confident/v2";

export const IngestionDataModel = {
  TRACE: "TRACE",
  SPAN: "SPAN",
  THREAD: "THREAD",
} as const;
export type IngestionDataModel =
  (typeof IngestionDataModel)[keyof typeof IngestionDataModel];

export const AssignmentStrategy = {
  /** Every item goes to one reviewer. */
  SINGLE_USER: "SINGLE_USER",
  /** Items are dealt out in turn. */
  ROUND_ROBIN: "ROUND_ROBIN",
  RANDOM: "RANDOM",
} as const;
export type AssignmentStrategy =
  (typeof AssignmentStrategy)[keyof typeof AssignmentStrategy];

/** Who reviews what a task collects, and how it's shared out. */
export interface AssignmentConfig {
  strategy?: AssignmentStrategy;
  reviewerEmails?: string[];
}

export type FilterOperator = "AND" | "OR";

export interface Filter {
  /** The property to match, such as `"Trace Name"`, as the platform names it. */
  category: string;
  /** How to compare, such as `"Is"` or `"Is not empty"`. */
  condition: string;
  value?: string | number | string[];
  /** The key to look up, for a category such as `"Metadata"`. */
  key?: string;
}

export interface FilterGroup {
  operator: FilterOperator;
  filters: Filter[];
}

export interface FilterSet {
  operator: FilterOperator;
  groups: FilterGroup[];
}

export type IngestionSpanType = "LLM" | "TOOL" | "RETRIEVER" | "AGENT" | "SPAN";

/**
 * Everything a task can be set to. When updating one, `undefined` leaves a
 * setting as it is, and `null` clears it.
 */
export interface IngestionTaskSettings {
  description?: string | null;
  /** A new task collects nothing until it's enabled. */
  enabled?: boolean;
  /** The fraction of matching items to collect, from 0 to 1. */
  sampleRate?: number;
  filters?: FilterSet;
  /** Collect only one kind of span. */
  spanType?: IngestionSpanType | null;
  assignmentConfig?: AssignmentConfig;
}

export interface IngestionTaskSummary {
  id: string;
  name: string;
  enabled: boolean;
  dataModel: IngestionDataModel;
}

export interface IngestionTask extends IngestionTaskSummary {
  description: string | null;
  sampleRate: number;
  filters: FilterSet | null;
  spanType: IngestionSpanType | null;
  assignmentConfig: AssignmentConfig;
  reviewers: UserReference[];
  createdAt: string;
  updatedAt: string;
}

export function assignmentFields(config: AssignmentConfig | undefined) {
  return {
    assignmentStrategy: config?.strategy,
    reviewerEmails: config?.reviewerEmails,
  };
}

export function assignmentConfigFrom(
  data: Record<string, any>,
): AssignmentConfig {
  return {
    strategy: data.assignmentStrategy ?? undefined,
    reviewerEmails: (data.reviewers ?? []).map(
      ({ email }: UserReference) => email,
    ),
  };
}
