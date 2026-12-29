// Labels a test case with a decision model (Jev), which gives each label a
// probability rather than writing an answer.

import type {
  ClassifiableTestCase,
  Classification,
  Label,
} from "@/classifiers/base-classifier";
import { NONE_LABEL } from "@/classifiers/base-classifier";
import type { Classifier } from "@/classifiers/classifier";
import {
  fieldsOf,
  fitFields,
  fitTrace,
  fitTurns,
  singleTurnFields,
  traceOf,
  turnsOf,
} from "@/classifiers/content";
import { generate, isUnreadable, stopwatch } from "@/classifiers/generate";
import { findByName, saysNothingApplies } from "@/classifiers/labels";
import { CandidateLabelsSchema } from "@/classifiers/schema";
import { jsonable, serialize, type JsonObject } from "@/classifiers/serialize";
import { EvalMode } from "@/config/eval-mode";
import { recordConfidence } from "@/metrics/system-one/decision";
import { initializeModel } from "@/metrics/utils";
import type { DeepEvalBaseSystemOneModel } from "@/models/system-one/base-system-one-model";
import {
  JEV_MAX_REQUEST_TOKENS,
  JEV_MAX_STATE_TOKENS,
} from "@/models/system-one/constants";
import { estimateTokens, pythonJson } from "@/models/system-one/limits";
import type {
  ChoiceAnswer,
  NoulAnswer,
  SystemOneQuestion,
} from "@/models/system-one/schema";
import { resolveTemplate } from "@/templates/resolver";
import { ConversationalTestCase } from "@/test-case";

const CANDIDATE_COUNT = 5;
const DEFAULT_MIN_PROBABILITY = 0.5;
const REQUEST_TOKEN_MARGIN = 2_000;
/** On the low side, as quotes and line breaks take more once they're JSON. */
const CHARS_PER_TOKEN = 2.5;
const NO_ISSUE_LABEL = "NO_ISSUE";
const NO_ISSUE_DESCRIPTION =
  "The agent behaved correctly; none of these describe a problem in what the agent did.";
const NONE_DESCRIPTION =
  "None of the other options fit. Pick this when no label's criteria match.";

interface Content {
  state: JsonObject;
  /** What the prompts have to know about it. */
  shape: {
    multi_turn: boolean;
    traced: boolean;
  };
  metadataDescription?: string;
}

/** One classifier's question about a set of labels. */
interface Ask {
  classifier: Classifier;
  labels: Label[];
  /** Ask about each label, rather than which one is best. */
  perLabel: boolean;
  minConfidence?: number;
  discovered: boolean;
}

/**
 * Label one test case with several classifiers in one request. They have to be
 * in the `decision_model` eval mode and share a `decisionModel`. The results are
 * on the classifiers.
 */
export async function classifyWithDecisionModel(
  classifiers: Classifier[],
  testCase: ClassifiableTestCase,
  options: {
    /** What `testCase.metadata` holds. It's left out without this. */
    metadataDescription?: string;
  } = {},
): Promise<void> {
  const model = sharedModel(classifiers);
  classifiers.forEach((classifier) => classifier.start(testCase));
  const content = contentOf(
    testCase,
    contentBudget(classifiers[0].maxContentChars, model),
    options.metadataDescription,
  );

  const stopClassifying = stopwatch();
  await answer(
    model,
    content,
    classifiers
      .filter(({ labels }) => labels.length > 0)
      .map((classifier) => ({
        classifier,
        labels: classifier.labels,
        perLabel: classifier.multiLabel,
        minConfidence: classifier.reviewConfig?.minConfidence,
        discovered: false,
      })),
  );
  const classifying = stopClassifying();
  for (const classifier of classifiers)
    classifier.steps.classification = classifier.snapshot(classifying);

  const stopSuggesting = stopwatch();
  const undecided = classifiers.filter(
    ({ labelDiscoveryConfig, classifications }) =>
      labelDiscoveryConfig && classifications.length === 0,
  );
  const suggested = await Promise.all(
    undecided.map(async (classifier) => ({
      classifier,
      labels: await proposeLabels(classifier, content),
      perLabel: false,
      minConfidence: classifier.labelDiscoveryConfig?.minConfidence,
      discovered: true,
    })),
  );
  await answer(
    model,
    content,
    suggested.filter(({ labels }) => labels.length > 0),
  );
  for (const { classifier, labels } of suggested)
    reuseLabel(classifier, labels);
  const suggesting = stopSuggesting();
  for (const classifier of undecided)
    classifier.steps.suggestion = classifier.snapshot(suggesting);

  classifiers.forEach(finish);
}

/** What's asked for, or less when that's all the model takes. */
function contentBudget(
  maxContentChars: number,
  { maxStateTokens = JEV_MAX_STATE_TOKENS }: DeepEvalBaseSystemOneModel,
): number {
  if (maxStateTokens === null) return maxContentChars;
  const tokens = Math.max(maxStateTokens - REQUEST_TOKEN_MARGIN, 0);
  return Math.min(maxContentChars, Math.floor(tokens * CHARS_PER_TOKEN));
}

function sharedModel(classifiers: Classifier[]): DeepEvalBaseSystemOneModel {
  const model = classifiers[0]?.decisionModel;
  for (const { name, evalMode, decisionModel } of classifiers) {
    if (evalMode !== EvalMode.SYSTEM_ONE)
      throw new Error(
        `Classifier '${name}' is not in the 'decision_model' eval mode.`,
      );
    if (decisionModel !== model)
      throw new Error(
        "Classifiers asked together must share one 'decisionModel'.",
      );
  }
  if (!model)
    throw new Error(
      "classifyWithDecisionModel() needs at least one classifier.",
    );
  return model;
}

function finish(classifier: Classifier): void {
  const [top] = classifier.classifications;
  classifier.label = top?.label;
  if (classifier.includeReason)
    classifier.reason = top
      ? top.reason
      : "The decision model found no label that fits.";
  if (!top && !classifier.allowNone)
    classifier.error = "Judge returned no usable label.";
}

// ==========================================
// Asking
// ==========================================

const keyOf = (ask: number, label?: number) =>
  label === undefined ? String(ask) : `${ask}#${label}`;

async function answer(
  model: DeepEvalBaseSystemOneModel,
  content: Content,
  asks: Ask[],
): Promise<void> {
  if (asks.length === 0) return;
  const questions = Object.assign(
    {},
    ...asks.map((ask, i) => questionsFor(ask, i, content)),
  );
  const decisions = await Promise.all(
    inRequests(model, content.state, questions).map((request) =>
      model.decide(content.state, request),
    ),
  );
  const nouls: Record<string, NoulAnswer> = {};
  const choices: Record<string, ChoiceAnswer> = {};
  for (const { answers, ...usage } of decisions) {
    Object.assign(nouls, answers.nouls);
    Object.assign(choices, answers.choices);
    // Tokens can't be split between classifiers, but cost can.
    for (const { classifier } of asks)
      if (asks.length === 1) classifier.accrueUsage(usage);
      else
        classifier.accrueCost(
          usage.cost == null ? null : usage.cost / asks.length,
        );
  }
  asks.forEach((ask, i) => {
    ask.classifier.classifications = ask.perLabel
      ? fromNouls(ask, i, nouls)
      : fromChoice(ask, choices[keyOf(i)]);
  });
}

/** Splits what's too much for one request. */
function inRequests(
  { maxRequestTokens = JEV_MAX_REQUEST_TOKENS }: DeepEvalBaseSystemOneModel,
  state: JsonObject,
  questions: Record<string, SystemOneQuestion>,
): Record<string, SystemOneQuestion>[] {
  if (maxRequestTokens === null) return [questions];
  const budget =
    maxRequestTokens - estimateTokens(state) - REQUEST_TOKEN_MARGIN;
  const requests: Record<string, SystemOneQuestion>[] = [{}];
  let used = 0;
  for (const [key, question] of Object.entries(questions)) {
    const tokens = estimateTokens({ [key]: question });
    if (used > 0 && used + tokens > budget) {
      requests.push({});
      used = 0;
    }
    requests[requests.length - 1][key] = question;
    used += tokens;
  }
  return requests;
}

function questionsFor(
  { classifier, labels, perLabel }: Ask,
  index: number,
  content: Content,
): Record<string, SystemOneQuestion> {
  const { name, description, allowNone, findsIssues, agentProfile } =
    classifier;
  const instructions = (question: string) => ({
    question,
    content_format: contentFormat(content),
    ...(description && { classifier_purpose: description }),
    ...(agentProfile?.description && {
      application: agentProfile.description,
    }),
  });
  if (perLabel)
    return Object.fromEntries(
      labels.map((label, i) => [
        keyOf(index, i),
        {
          type: "noul",
          instructions: instructions(
            render("label_applies", {
              name,
              label: label.name,
              ...content.shape,
            }),
          ),
          true: label.description || `The content shows "${label.name}".`,
          false: "The content does not meet the label's description.",
        },
      ]),
    );
  const options: Record<string, string | null> = Object.fromEntries(
    labels.map((label) => [label.name, label.description ?? null]),
  );
  if (findsIssues) options[NO_ISSUE_LABEL] = NO_ISSUE_DESCRIPTION;
  else if (allowNone) options[NONE_LABEL] = NONE_DESCRIPTION;
  return {
    [keyOf(index)]: {
      type: "choice",
      instructions: instructions(
        render("classify", {
          name,
          allow_none: allowNone,
          issue: findsIssues,
          ...content.shape,
        }),
      ),
      options,
    },
  };
}

const render = (prompt: string, variables: Record<string, unknown>) =>
  resolveTemplate(
    "classifiers",
    "Classifier",
    `_experimental_decision_model_${prompt}`,
    variables,
  );

const contentFormat = ({ shape, metadataDescription }: Content) =>
  render("content_format", {
    ...shape,
    metadata_description: metadataDescription ?? null,
  });

// ==========================================
// Answers
// ==========================================

const round = (value: number) => Math.round(value * 10_000) / 10_000;

function fromChoice(
  ask: Ask,
  answer: ChoiceAnswer | undefined,
): Classification[] {
  if (!answer) return [];
  recordConfidence(ask.classifier, { answer });
  const label = ask.labels.find(({ name }) => name === answer.choice);
  const confidence = round(answer.confidence);
  // Not one of the labels when it picked that none fit.
  if (!label || confidence < (ask.minConfidence ?? 0)) return [];
  return [classificationOf(ask, label, confidence, answer)];
}

function fromNouls(
  ask: Ask,
  index: number,
  nouls: Record<string, NoulAnswer>,
): Classification[] {
  const answered = ask.labels
    .map((label, i) => ({ label, answer: nouls[keyOf(index, i)] }))
    .filter(({ answer }) => answer !== undefined);
  recordConfidence(
    ask.classifier,
    Object.fromEntries(
      answered.map(({ label, answer }) => [label.name, answer]),
    ),
  );
  return answered
    .filter(
      ({ answer }) =>
        answer.probability >= (ask.minConfidence ?? DEFAULT_MIN_PROBABILITY),
    )
    .sort((a, b) => b.answer.probability - a.answer.probability)
    .map(({ label, answer }) =>
      classificationOf(ask, label, round(answer.probability), {
        choice: label.name,
        probabilities: { [label.name]: answer.probability },
        confidence: answer.confidence,
      }),
    );
}

const classificationOf = (
  { classifier, discovered }: Ask,
  label: Label,
  confidence: number,
  answer: ChoiceAnswer,
): Classification => ({
  name: classifier.name,
  label: label.name,
  reason: classifier.includeReason ? explain(classifier, answer) : undefined,
  newLabelDescription: discovered ? label.description : undefined,
  evidence: [],
  confidence,
});

function explain(
  classifier: Classifier,
  { choice, probabilities, confidence }: ChoiceAnswer,
): string {
  const chosen = (probabilities[choice] ?? 0).toFixed(2);
  const alternatives = Object.entries(probabilities)
    .filter(([name]) => name !== choice)
    .sort(([, a], [, b]) => b - a)
    .map(([name, probability]) => `${name} ${probability.toFixed(2)}`);
  return (
    `Decided by ${classifier.decisionModel?.getModelName()}. ` +
    `Label "${choice}" (P=${chosen}, confidence=${confidence.toFixed(2)}).` +
    (alternatives.length ? ` Alternatives: ${alternatives.join(", ")}.` : "")
  );
}

// ==========================================
// Content
// ==========================================

function contentOf(
  testCase: ClassifiableTestCase,
  budget: number,
  metadataDescription?: string,
): Content {
  const isConversation = testCase instanceof ConversationalTestCase;
  const traced = !isConversation && testCase._traceDict != null;
  let state: JsonObject;
  if (isConversation) {
    const fields = fitFields(
      fieldsOf(testCase),
      Math.floor(budget / 2),
      serialize,
    );
    state = {
      turns: fitTurns(turnsOf(testCase), budget - serialize(fields).length),
      ...(Object.keys(fields).length > 0 && { test_case: fields }),
    };
  } else if (traced) {
    state = { trace: fitTrace(traceOf(testCase), budget) };
  } else {
    state = {
      test_case: fitFields(singleTurnFields(testCase), budget, serialize),
    };
  }
  const { metadata } = testCase;
  const hasMetadata =
    !!metadataDescription && !!metadata && Object.keys(metadata).length > 0;
  if (hasMetadata) state.metadata = metadata;
  return {
    state: jsonable(state),
    shape: { multi_turn: isConversation, traced },
    metadataDescription: hasMetadata ? metadataDescription : undefined,
  };
}

// ==========================================
// Label discovery
// ==========================================

/** A decision model can't write, so an LLM proposes labels for it to choose from. */
async function proposeLabels(
  classifier: Classifier,
  content: Content,
): Promise<Label[]> {
  const prompt = render("candidate_labels", {
    content_format: contentFormat(content),
    app_description: classifier.agentProfile?.description ?? null,
    name: classifier.name,
    description: classifier.description ?? null,
    existing_labels: classifier.labels
      .map(({ name }) => `"${name}"`)
      .join(", "),
    count: CANDIDATE_COUNT,
    content: pythonJson(content.state),
  });
  const { model } = initializeModel(classifier.labelDiscoveryConfig?.model);
  let proposed: { name: string; description: string }[];
  try {
    ({ labels: proposed } = await generate(
      classifier,
      prompt,
      CandidateLabelsSchema,
      model,
      1,
    ));
  } catch (error) {
    // Anything else means that nothing was proposed, not that nothing fits.
    if (!isUnreadable(error)) throw error;
    proposed = [];
  }
  // Those found for earlier test cases come first, to be used again.
  const known = classifier.labelPool.labels.filter(
    ({ name }) => !findByName(name, classifier.labels),
  );
  const added: Label[] = [];
  for (const each of proposed) {
    const name = each.name.trim();
    const description = each.description.trim();
    if (
      !name ||
      !description ||
      [NONE_LABEL, NO_ISSUE_LABEL].includes(name.toUpperCase()) ||
      saysNothingApplies(name, classifier.name) ||
      findByName(name, [...classifier.labels, ...known, ...added])
    )
      continue;
    added.push({ name, description });
  }
  const max = classifier.labelDiscoveryConfig?.maxNewLabels ?? CANDIDATE_COUNT;
  return [...known, ...added.slice(0, Math.min(max, CANDIDATE_COUNT))];
}

/** Keep the label that was picked for the test cases after this one. */
function reuseLabel(classifier: Classifier, proposed: Label[]): void {
  const pool = classifier.labelPool.labels;
  for (const { label } of classifier.classifications) {
    const picked = proposed.find(({ name }) => name === label);
    if (picked && !findByName(picked.name, pool)) pool.push(picked);
  }
}
