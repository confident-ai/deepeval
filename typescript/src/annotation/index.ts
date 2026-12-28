import { validateAPIAnnotation } from "@/annotation/utils";
import { APIAnnotation } from "@/annotation/api";
import { Api, Endpoints, HttpMethods } from "@/confident";

export * from "@/annotation/api";

/** Returns the annotation's id. */
export const sendAnnotation = async ({
  rating,
  traceUuid,
  spanUuid,
  threadId,
  expectedOutput,
  expectedOutcome,
  explanation,
  type,
  userId,
  projectId,
}: APIAnnotation & { projectId?: string }): Promise<string> => {
  const apiAnnotation = validateAPIAnnotation({
    rating,
    traceUuid,
    spanUuid,
    threadId,
    expectedOutput,
    expectedOutcome,
    explanation,
    type,
    userId,
  });
  const api = new Api();

  const response = await api.sendRequest(
    HttpMethods.POST,
    Endpoints.ANNOTATION_ENDPOINT,
    apiAnnotation,
    undefined,
    undefined,
    undefined,
    projectId,
  );
  return response?.data?.id;
};
