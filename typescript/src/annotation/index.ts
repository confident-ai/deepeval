import { validateAPIAnnotation } from "@/annotation/utils";
import type {
  APIAnnotation,
  Annotation,
  AnnotationFieldType,
  AnnotationList,
  AnnotationValue,
} from "@/annotation/api";
import { Api, Endpoints, HttpMethods } from "@/confident/api";
import { callApi } from "@/confident/v2";
import { serializeImagesMapping } from "@/test-case/mllm-image";

export * from "@/annotation/api";
export * from "@/annotation/queue";
export * from "@/confident/ingestion";

/** Returns the annotation's id. It can take a minute to show up in a list. */
export const sendAnnotation = async ({
  projectId,
  ...annotation
}: APIAnnotation & { projectId?: string }): Promise<string> => {
  const body = validateAPIAnnotation(annotation);
  const { data } = await callApi<{ id: string }>(new Api(), {
    method: HttpMethods.POST,
    endpoint: Endpoints.V2_ANNOTATIONS_ENDPOINT,
    body: {
      ...body,
      imagesMapping: serializeImagesMapping([
        body.expectedOutput,
        body.expectedOutcome,
        body.explanation,
        body.value,
      ]),
    },
    projectId,
  });
  return data.id;
};

export interface ListAnnotationsParams {
  /** Only the ones on this trace. */
  traceUuid?: string;
  spanUuid?: string;
  threadId?: string;
  fieldType?: AnnotationFieldType;
  /** Left at or after this time. Defaults to 60 days ago. */
  start?: Date | string;
  /** Left before this time. Defaults to now. */
  end?: Date | string;
  /** Defaults to `createdAt`. */
  sortBy?: "createdAt" | "rating";
  /** Oldest or lowest first. Defaults to false. */
  ascending?: boolean;
  page?: number;
  pageSize?: number;
  projectId?: string;
}

export async function listAnnotations({
  projectId,
  ...query
}: ListAnnotationsParams = {}): Promise<AnnotationList> {
  const { data } = await callApi<AnnotationList>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_ANNOTATIONS_ENDPOINT,
    query,
    projectId,
  });
  return data;
}

export async function getAnnotation(
  annotationId: string,
  { projectId }: { projectId?: string } = {},
): Promise<Annotation> {
  const { data } = await callApi<Annotation>(new Api(), {
    method: HttpMethods.GET,
    endpoint: Endpoints.V2_ANNOTATION_ENDPOINT,
    path: { annotationId },
    projectId,
  });
  return data;
}

export interface UpdateAnnotationParams {
  /** Only changes along with `value`. */
  fieldType?: AnnotationFieldType;
  value?: AnnotationValue;
  explanation?: string;
  expectedOutput?: string;
  expectedOutcome?: string;
  projectId?: string;
}

/** What's left out stays as it is. Returns the annotation's id. */
export async function updateAnnotation(
  annotationId: string,
  { projectId, ...body }: UpdateAnnotationParams,
): Promise<string> {
  const { data } = await callApi<{ id: string }>(new Api(), {
    method: HttpMethods.PUT,
    endpoint: Endpoints.V2_ANNOTATION_ENDPOINT,
    path: { annotationId },
    body: {
      ...body,
      imagesMapping: serializeImagesMapping([
        body.explanation,
        body.expectedOutput,
        body.expectedOutcome,
        body.value,
      ]),
    },
    projectId,
  });
  return data.id;
}
