import {
  APIAnnotation,
  AnnotationFieldType,
  AnnotationType,
  AnnotationValue,
} from "@/annotation/api";

function valueOf({ rating, type, fieldType, value }: APIAnnotation): {
  fieldType?: AnnotationFieldType;
  value: AnnotationValue;
} {
  if (rating != null && value != null)
    throw new Error("Only one of 'rating' or 'value' should be provided.");
  if (value != null) return { fieldType, value };
  if (rating == null)
    throw new Error("Either 'rating' or 'value' must be provided.");

  const kind = type ?? fieldType ?? AnnotationType.THUMBS_RATING;
  if (fieldType !== undefined && fieldType !== kind)
    throw new Error("'type' and 'fieldType' must be the same kind of rating.");
  if (kind === AnnotationType.FIVE_STAR_RATING) {
    if (rating < 1 || rating > 5)
      throw new Error("Five star rating must be between 1 and 5.");
    return { fieldType: kind, value: rating };
  }
  if (kind !== AnnotationType.THUMBS_RATING)
    throw new Error("'rating' is for ratings. Pass 'value' for other fields.");
  if (rating !== 0 && rating !== 1)
    throw new Error("Thumbs rating must be either 0 or 1.");
  return { fieldType: AnnotationType.THUMBS_RATING, value: rating === 1 };
}

/** Check an annotation, and turn a `rating` into the API's `value`. */
export const validateAPIAnnotation = (
  apiAnnotation: APIAnnotation,
): Omit<APIAnnotation, "rating" | "type"> => {
  const { traceUuid, spanUuid, threadId } = apiAnnotation;
  const idCount = [traceUuid, spanUuid, threadId].filter(Boolean).length;
  if (idCount > 1) {
    throw new Error(
      "Only one of 'traceUuid', 'spanUuid', or 'threadId' should be provided.",
    );
  }
  if (idCount === 0) {
    throw new Error(
      "One of 'traceUuid', 'spanUuid', or 'threadId' must be provided.",
    );
  }

  if (threadId && apiAnnotation.expectedOutput) {
    throw new Error("Expected output cannot be provided for threads.");
  }

  if (!threadId && apiAnnotation.expectedOutcome) {
    throw new Error("Expected outcome cannot be provided for traces or spans.");
  }

  return {
    ...valueOf(apiAnnotation),
    name: apiAnnotation.name,
    traceUuid: traceUuid || undefined,
    spanUuid: spanUuid || undefined,
    threadId: threadId || undefined,
    expectedOutput: apiAnnotation.expectedOutput || undefined,
    expectedOutcome: apiAnnotation.expectedOutcome || undefined,
    explanation: apiAnnotation.explanation,
    userId: apiAnnotation.userId,
  };
};
