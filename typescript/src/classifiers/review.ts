// A second opinion on each label, which drops those that don't hold up.

import type { Classification } from "@/classifiers/base-classifier";
import type {
  ClassificationPrompt,
  ClassificationReview,
  Classifier,
} from "@/classifiers/classifier";
import {
  generate,
  isProgrammingError,
  isUnreadable,
} from "@/classifiers/generate";
import type { LabelReview } from "@/classifiers/schema";
import { getLogger } from "@/logger";
import { pythonJson } from "@/models/system-one/limits";

const logger = getLogger("deepeval.classifiers");

export async function reviewClassifications(
  classifier: Classifier,
  prompt: ClassificationPrompt,
  minConfidence: number,
): Promise<ClassificationReview[]> {
  const reviewed = await Promise.all(
    classifier.classifications.map(async (classification) => ({
      classification,
      review: await ask(
        classifier,
        reviewPrompt(classifier, classification, prompt),
      ),
    })),
  );

  const kept: Classification[] = [];
  const dropped: typeof reviewed = [];
  const reviews = reviewed.map((each): ClassificationReview => {
    const { classification, review } = each;
    const label = classification.label as string;
    if (review === "no response") {
      kept.push(classification);
      return { label, kept: true, reason: "The reviewer did not respond." };
    }
    if (review === "unreadable") {
      dropped.push(each);
      return { label, kept: false, reason: "The review could not be read." };
    }
    const { confidence, explanation: reason } = review;
    classification.confidence = confidence;
    const isKept = confidence >= minConfidence;
    if (isKept) kept.push(classification);
    else dropped.push(each);
    return { label, kept: isKept, confidence, reason };
  });

  // The most certain first, and those that weren't reviewed last.
  kept.sort((a, b) => (b.confidence ?? -1) - (a.confidence ?? -1));
  classifier.classifications = kept;
  classifier.label = kept[0]?.label;
  if (kept.length) classifier.reason = kept[0].reason;
  else if (dropped.length && classifier.includeReason)
    classifier.reason = whyDropped(dropped);
  return reviews;
}

type ReviewAnswer = LabelReview | "no response" | "unreadable";

async function ask(
  classifier: Classifier,
  prompt: string,
): Promise<ReviewAnswer> {
  const { schema, explain } = classifier.reviewSchema;
  try {
    const review = await generate(classifier, prompt, schema);
    return { confidence: review.confidence, explanation: explain(review) };
  } catch (error) {
    if (isUnreadable(error)) return "unreadable";
    if (isProgrammingError(error)) throw error;
    logger.warning(
      `Review call failed; keeping the label: ${(error as Error).message}`,
    );
    return "no response";
  }
}

function whyDropped(
  dropped: { classification: Classification; review: ReviewAnswer }[],
): string {
  const confidenceOf = (review: ReviewAnswer) =>
    typeof review === "string" ? -1 : review.confidence;
  const { classification, review } = dropped.reduce((best, each) =>
    confidenceOf(each.review) > confidenceOf(best.review) ? each : best,
  );
  if (typeof review === "string")
    return `Proposed "${classification.label}" but its review could not be read.`;
  return `Proposed "${classification.label}" but review dropped it. ${review.explanation}`.trim();
}

function reviewPrompt(
  classifier: Classifier,
  classification: Classification,
  { subject, content }: ClassificationPrompt,
): string {
  const declared = classifier.labels.find(
    ({ name }) => name === classification.label,
  );
  const appDescription = classifier.agentProfile?.description;
  return classifier.getPrompt("review_label", {
    subject,
    label: pythonJson({
      name: classification.label,
      description:
        (declared
          ? declared.description
          : classification.newLabelDescription) ?? null,
      passages: classification.evidence.map(({ quote }) => quote),
    }),
    content,
    app_description: appDescription ?? null,
    app_note: appDescription ? classifier.getPrompt("review_app_note") : "",
  });
}
