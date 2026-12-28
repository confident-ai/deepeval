import type {
  AnnotateQueueItemResult,
  AnnotationQueue,
  AnnotationQueueItemList,
  AnnotationQueueList,
  AnnotationQueueType,
  BatchAnnotateItemResult,
  QueueIngestionTask,
  QueueItemAnnotation,
  QueueItemStatus,
  QueueItemWork,
} from "@/annotation/api";
import { Api, Endpoints, HttpMethods } from "@/confident/api";
import {
  assignmentConfigFrom,
  assignmentFields,
  type IngestionDataModel,
  type IngestionTaskSettings,
  type IngestionTaskSummary,
} from "@/confident/ingestion";
import { callApi } from "@/confident/v2";
import { serializeImagesMapping } from "@/test-case/mllm-image";

interface ProjectOption {
  /** The project to use, when it isn't the API key's own. */
  projectId?: string;
}

interface PageOptions extends ProjectOption {
  page?: number;
  pageSize?: number;
}

// ==========================================
// Queues
// ==========================================

export interface CreateAnnotationQueueParams extends ProjectOption {
  /** Unique in your project. */
  name: string;
  /** What it mainly holds. It can hold any mix whatever this is. */
  type?: AnnotationQueueType;
  /** A form, made on the platform, to ask of every item. */
  formId?: string;
  tags?: string[];
}

/** Returns the queue's id. */
export async function createAnnotationQueue({
  projectId,
  ...body
}: CreateAnnotationQueueParams): Promise<string> {
  const { data } = await callApi<{ id: string }>(new Api(), {
    method: HttpMethods.POST,
    endpoint: Endpoints.V2_ANNOTATION_QUEUES_ENDPOINT,
    body,
    projectId,
  });
  return data.id;
}

export interface ListAnnotationQueuesParams extends PageOptions {
  type?: AnnotationQueueType;
  /** Only the ones with this in their name. */
  searchTerm?: string;
}

export async function listAnnotationQueues({
  projectId,
  ...query
}: ListAnnotationQueuesParams = {}): Promise<AnnotationQueueList> {
  const { data } = await callApi<AnnotationQueueList>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_ANNOTATION_QUEUES_ENDPOINT,
    query,
    projectId,
  });
  return data;
}

export async function getAnnotationQueue(
  queueId: string,
  { projectId }: ProjectOption = {},
): Promise<AnnotationQueue> {
  const { data } = await callApi<AnnotationQueue>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
    path: { annotationQueueId: queueId },
    projectId,
  });
  return data;
}

export interface UpdateAnnotationQueueParams extends ProjectOption {
  name?: string;
  /** `null` detaches the current form. */
  formId?: string | null;
  /** Replaces the tags it has. */
  tags?: string[];
}

/** What's left out stays as it is. */
export async function updateAnnotationQueue(
  queueId: string,
  { projectId, ...body }: UpdateAnnotationQueueParams,
): Promise<AnnotationQueue> {
  const { data } = await callApi<AnnotationQueue>(new Api(), {
    method: HttpMethods.PUT,
    endpoint: Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
    path: { annotationQueueId: queueId },
    body,
    projectId,
  });
  return data;
}

export async function deleteAnnotationQueue(
  queueId: string,
  { projectId }: ProjectOption = {},
): Promise<void> {
  await callApi(new Api(), {
    method: HttpMethods.DELETE,
    endpoint: Endpoints.V2_ANNOTATION_QUEUE_ENDPOINT,
    path: { annotationQueueId: queueId },
    projectId,
  });
}

// ==========================================
// Items
// ==========================================

export interface AddQueueItemsParams extends ProjectOption {
  /** Set exactly one of the traces, spans or threads. */
  traceUuids?: string[];
  spanUuids?: string[];
  threadIds?: string[];
  /** Who reviews them. Anyone can when it's not set. */
  assignedToEmail?: string;
}

/** Items already in the queue are skipped. Returns the new items' ids. */
export async function addQueueItems(
  queueId: string,
  { projectId, ...body }: AddQueueItemsParams,
): Promise<string[]> {
  const { traceUuids, spanUuids, threadIds } = body;
  const given = [traceUuids, spanUuids, threadIds].filter((ids) => ids != null);
  if (given.length !== 1)
    throw new Error(
      "Pass exactly one of 'traceUuids', 'spanUuids' or 'threadIds'.",
    );
  const { data } = await callApi<{ ids: string[] }>(new Api(), {
    method: HttpMethods.POST,
    endpoint: Endpoints.V2_ANNOTATION_QUEUE_ITEMS_ENDPOINT,
    path: { annotationQueueId: queueId },
    body,
    projectId,
  });
  return data.ids;
}

export async function listQueueItems(
  queueId: string,
  { projectId, ...query }: { status?: QueueItemStatus } & PageOptions = {},
): Promise<AnnotationQueueItemList> {
  const { data } = await callApi<AnnotationQueueItemList>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_ANNOTATION_QUEUE_ITEMS_ENDPOINT,
    path: { annotationQueueId: queueId },
    query,
    projectId,
  });
  return data;
}

function withImages<Work extends QueueItemWork>(work: Work) {
  return {
    ...work,
    annotations: work.annotations?.map((annotation) => ({
      ...annotation,
      imagesMapping: serializeImagesMapping([
        annotation.explanation,
        annotation.expectedOutput,
        annotation.expectedOutcome,
      ]),
    })),
  };
}

/** Rate one item, and answer the questions on the queue's form. */
export async function annotateQueueItem(
  queueId: string,
  queueItemId: string,
  { projectId, ...work }: QueueItemWork & ProjectOption,
): Promise<AnnotateQueueItemResult> {
  const { data } = await callApi<AnnotateQueueItemResult>(new Api(), {
    method: HttpMethods.POST,
    endpoint: Endpoints.V2_ANNOTATION_QUEUE_ITEM_ANNOTATE_ENDPOINT,
    path: { annotationQueueId: queueId, queueItemId },
    body: withImages(work),
    projectId,
  });
  return data;
}

/**
 * Annotate several items in one call. Each is handled on its own, so check
 * every result's `success`. The options apply to items that don't set theirs.
 */
export async function batchAnnotateQueueItems(
  queueId: string,
  items: QueueItemAnnotation[],
  {
    projectId,
    ...defaults
  }: Pick<QueueItemWork, "annotatorEmail" | "markAsCompleted"> &
    ProjectOption = {},
): Promise<BatchAnnotateItemResult[]> {
  const { data } = await callApi<{ results: BatchAnnotateItemResult[] }>(
    new Api(),
    {
      method: HttpMethods.POST,
      endpoint: Endpoints.V2_ANNOTATION_QUEUE_BATCH_ANNOTATE_ENDPOINT,
      path: { annotationQueueId: queueId },
      body: { items: items.map(withImages), ...defaults },
      projectId,
    },
  );
  return data.results;
}

// ==========================================
// Ingestion tasks
// ==========================================

export interface QueueIngestionTaskSettings extends IngestionTaskSettings {
  /** The most items the task will ever add. */
  maxItems?: number | null;
}

export interface CreateQueueIngestionTaskParams
  extends QueueIngestionTaskSettings,
    ProjectOption {
  name: string;
  dataModel: IngestionDataModel;
}

function queueIngestionTaskFrom(data: Record<string, any>): QueueIngestionTask {
  const { assignmentStrategy: _strategy, ...task } = data;
  return {
    ...task,
    assignmentConfig: assignmentConfigFrom(data),
  } as QueueIngestionTask;
}

/**
 * Fill a queue from production as traces, spans or threads come in. Returns
 * the task's id.
 */
export async function createQueueIngestionTask(
  queueId: string,
  { projectId, assignmentConfig, ...body }: CreateQueueIngestionTaskParams,
): Promise<string> {
  const { data } = await callApi<{ id: string }>(new Api(), {
    method: HttpMethods.POST,
    endpoint: Endpoints.V2_QUEUE_INGESTION_TASKS_ENDPOINT,
    path: { annotationQueueId: queueId },
    body: { ...body, ...assignmentFields(assignmentConfig) },
    projectId,
  });
  return data.id;
}

export async function listQueueIngestionTasks(
  queueId: string,
  {
    dataModel,
    projectId,
  }: { dataModel?: IngestionDataModel } & ProjectOption = {},
): Promise<IngestionTaskSummary[]> {
  const { data } = await callApi<{
    queueIngestionTasks: IngestionTaskSummary[];
  }>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_QUEUE_INGESTION_TASKS_ENDPOINT,
    path: { annotationQueueId: queueId },
    query: { dataModel },
    projectId,
  });
  return data.queueIngestionTasks;
}

export async function getQueueIngestionTask(
  queueId: string,
  taskId: string,
  { projectId }: ProjectOption = {},
): Promise<QueueIngestionTask> {
  const { data } = await callApi<Record<string, any>>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
    path: { annotationQueueId: queueId, queueIngestionTaskId: taskId },
    projectId,
  });
  return queueIngestionTaskFrom(data);
}

export interface UpdateQueueIngestionTaskParams
  extends Partial<CreateQueueIngestionTaskParams> {
  /** Items already added stay where they are. */
  moveToQueueId?: string;
}

/** What's left out stays as it is, and `null` clears a setting. */
export async function updateQueueIngestionTask(
  queueId: string,
  taskId: string,
  {
    projectId,
    assignmentConfig,
    moveToQueueId,
    ...body
  }: UpdateQueueIngestionTaskParams,
): Promise<QueueIngestionTask> {
  const { data } = await callApi<Record<string, any>>(new Api(), {
    method: HttpMethods.PUT,
    endpoint: Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
    path: { annotationQueueId: queueId, queueIngestionTaskId: taskId },
    body: {
      ...body,
      ...assignmentFields(assignmentConfig),
      newAnnotationQueueId: moveToQueueId,
    },
    projectId,
  });
  return queueIngestionTaskFrom(data);
}

/** To stop a task but keep it, turn off `enabled` instead. */
export async function deleteQueueIngestionTask(
  queueId: string,
  taskId: string,
  { projectId }: ProjectOption = {},
): Promise<void> {
  await callApi(new Api(), {
    method: HttpMethods.DELETE,
    endpoint: Endpoints.V2_QUEUE_INGESTION_TASK_ENDPOINT,
    path: { annotationQueueId: queueId, queueIngestionTaskId: taskId },
    projectId,
  });
}
