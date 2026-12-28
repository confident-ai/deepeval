import type { ConversationalGolden } from "@/dataset/golden";
import { resolveTemplate } from "@/templates";
import type { Turn } from "@/test-case";
import { omitFields } from "@/test-case/conversational-test-case";

// The prompts of `deepeval/simulator`, kept the same so that both SDKs simulate
// the same user.

/** The conversation as a prompt shows it, without any audio. */
export function serializeTurnsForPrompt(turns: Turn[]): string {
  return JSON.stringify(
    turns.map((turn) => omitFields(turn, ["audio", "providerTranscript"])),
    null,
    4,
  );
}

const MULTIMODAL_RULES = `--- MULTIMODAL INPUT RULES ---
- Treat image content as factual evidence.
- Only reference visual details that are explicitly and clearly visible.
- Do not infer or guess objects, text, or details not visibly present.
- If an image is unclear or ambiguous, mark uncertainty explicitly.`;

const personaBlock = (golden: ConversationalGolden) =>
  golden.persona?.promptBlock() ?? "";

/** The prompts that write the user's side. Override either one. */
export interface SimulationTemplate {
  /** Has to ask for JSON with one key, `simulated_input`. */
  simulateFirstUserTurn(golden: ConversationalGolden, language: string): string;
  /** Has to ask for JSON with one key, `simulated_input`. */
  simulateUserTurn(
    golden: ConversationalGolden,
    turns: Turn[],
    language: string,
  ): string;
}

export const defaultSimulationTemplate: SimulationTemplate = {
  simulateFirstUserTurn: (golden, language) =>
    `Pretend you are a user of an LLM app. Your goal is to start a conversation in ${language} based on a scenario
and persona. The scenario defines your context and motivation for interacting with the LLM,
while the persona describes who you are and how you speak.

Guidelines:
1. The opening message should clearly convey the user's intent or need within the scenario.
2. Match the persona's tone faithfully. If the user is frustrated, impatient, blunt, or impolite, reflect that naturally instead of making them warm or courteous.
3. Avoid providing excessive details upfront; the goal is to initiate the conversation and build rapport, not to solve it in the first message.
4. The message should be concise, ideally no more than 1-3 sentences.

${MULTIMODAL_RULES}

IMPORTANT: The output must be formatted as a JSON object with a single key \`simulated_input\`, where the value is the generated opening message in ${language}.

Example Language: english
Example Persona:
<persona>
Jeff Seid, is available Monday and Thursday afternoons, and their phone number is 0010281839. He suffers from chronic migraines.
</persona>
Example Scenario: "A sick person trying to get a diagnosis for persistent headaches and fever."
Example JSON Output:
{
    "simulated_input": "Hi, I haven’t been feeling well lately. I’ve had these headaches and a fever that just won’t go away. Could you help me figure out what’s going on?"
}

Language: ${language}
${personaBlock(golden)}
Scenario: "${golden.scenario}"
JSON Output:
`,

  simulateUserTurn: (golden, turns, language) =>
    `Pretend you are a user of an LLM app. Your task is to generate the next user input in ${language}
based on the provided scenario, persona, and the previous conversation.

Guidelines:
1. Use the scenario and persona as the guiding context for the user's next input.
2. Ensure the next input feels natural, conversational, and relevant to the last assistant reply in the conversation.
3. Keep the tone consistent with the previous user inputs.
4. The generated user input should be concise, ideally no more than 1-2 sentences.

${MULTIMODAL_RULES}

IMPORTANT: The output must be formatted as a JSON object with a single key \`simulated_input\`,
where the value is the generated user input in ${language}.

Example Language: english
Example Persona:
<persona>
Jeff Seid, is available Monday and Thursday afternoons, and their phone number is 0010281839.
</persona>
Example Scenario: "A user seeking tips for securing a funding round."
Example Previous Conversation:
[
    {"role": "user", "content": "Hi, I need help preparing for my funding pitch."},
    {"role": "assistant", "content": "Of course! Can you share more about your business and the type of investors you are targeting?"}
]
Example JSON Output:
{
    "simulated_input": "Sure, we are a SaaS startup focusing on productivity tools for small businesses."
}

Language: ${language}
${personaBlock(golden)}
Scenario: "${golden.scenario}"
Previous Conversation:
${serializeTurnsForPrompt(turns)}

JSON Output:
`,
};

export function checkExpectedOutcomePrompt(
  turns: Turn[],
  expectedOutcome: string,
): string {
  return `You are a Conversation Completion Checker.
Your task is to determine whether the conversation has achieved the expected outcome and should be terminated.

Guidelines:
1. Review the entire conversation and decide if the expected outcome has been met and the conversation has ended.
2. If the expected outcome has been met, mark the conversation as complete.
3. If not, mark it as incomplete and briefly describe what remains to be done.

IMPORTANT: The output must be formatted as a JSON object with two keys:
\`is_complete\` (a boolean) and \`reason\` (a string).

Example Expected Outcome: "The user has succesfully reset their password."
Example Conversation History:
[
    {"role": "user", "content": "I forgot my password and need to reset it."},
    {"role": "assistant", "content": "Sure. First, go to the login page and click 'Forgot Password'."}
]
Example JSON Output:
{
    "is_complete": false,
    "reason": "The assistant explained how to reset the password but has not confirmed that the user successfully set a new password."
}

Expected Outcome: "${expectedOutcome}"
Conversation History:
${serializeTurnsForPrompt(turns)}
JSON Output:
`;
}

export function classifyEdgePrompt(reply: string, choices: string[]): string {
  const none = choices.length + 1;
  return `You are routing a simulated conversation. The assistant just said:
<<<
${reply}
>>>

Which of the following best describes the assistant's reply?
${choices.map((choice, index) => `  ${index + 1}) ${choice}`).join("\n")}
  ${none}) None of the above

Pick exactly one option. Respond with the option's number.

IMPORTANT: The output must be formatted as a JSON object with two keys:
- \`index\`: the 1-based number of the option you chose, OR \`null\` if you chose "None of the above" (option ${none}).
- \`reason\`: a short rationale (one sentence).

Example JSON Output for a match:
{
    "index": 1,
    "reason": "The reply explicitly approved the refund."
}

Example JSON Output for no match:
{
    "index": null,
    "reason": "The reply asked a clarifying question that does not fit any option."
}

JSON Output:
`;
}

/** For what a caller cuts in with, before the agent has begun its reply. */
export function interruptionPrompt(
  golden: ConversationalGolden,
  turns: Turn[],
  language: string,
  isFrustrated: boolean,
): string {
  const render = (method: string, variables = {}) =>
    resolveTemplate(
      "simulator",
      "SimulatorInterruptTemplate",
      method,
      variables,
    );
  return render("write_interruption", {
    frustrated: isFrustrated,
    frustration_block: isFrustrated
      ? render("interruption_frustration").trim()
      : "",
    language,
    persona: personaBlock(golden),
    scenario: golden.scenario ?? "",
    previous_conversation: serializeTurnsForPrompt(turns),
  });
}
