// The prompts of `PromptSynthesizerTemplate` in Python, kept the same. Only
// `scenarioFormat` is new: Python takes it, but never tells the model.

export function generateSyntheticPrompts({
  scenario,
  task,
  inputFormat,
  numGoldens,
}: {
  scenario: string;
  task: string;
  inputFormat: string;
  numGoldens: number;
}): string {
  return `Generate a series of input prompts from scratch based on the provided scenario, task, and output format.
        The inputs must align with the given scenario and task description, and conform to specified output format.

        **
        IMPORTANT: Please make sure to only return in JSON format, with the 'data' key as a list of JSON objects.
        You MUST TRY to generate ${numGoldens} data points.

        Example scenario: technical SWE typing SQL queries to query from a database called FAST_FOOD_RESTAURANTS
        Example task: Text2SQL LLM Assistant
        Example input format: SQL String
        Example num prompts: 2
        Example JSON:
        {
            "data": [
                {
                    "input": "SELECT * FROM menu"
                },
                {
                    "input": "SELECT AVG(price) FROM menu;"
                }
            ]  
        }

        You MUST include at least one statement as the input. \`input\` MUST be of \`${inputFormat}\` format.
        You MUST TRY to generate ${numGoldens} data points, unless the generated \`input\` is getting repetitive.
        **

        scenario: ${scenario}
        task: ${task}
        input format: ${inputFormat}
        num prompts: ${numGoldens}
        JSON:
        `;
}

export function generateSyntheticConversationalScenarios({
  scenario,
  conversationalTask,
  participantRoles,
  scenarioFormat,
  numGoldens,
}: {
  scenario: string;
  conversationalTask: string;
  participantRoles: string;
  scenarioFormat?: string;
  numGoldens: number;
}): string {
  const formatSection = scenarioFormat
    ? `\n        - Scenario MUST strictly adhere to the following format: ${scenarioFormat}`
    : "";
  return `
        Generate a series of conversational SCENARIOS from scratch based on the provided scenario description,
        conversational task, and participant roles.

        A SCENARIO is a narrative description of a situation in which a conversation naturally occurs.
        It is NOT a question, NOT a prompt, and NOT a user query. It MUST purely describe context.

        Each scenario MUST depict a realistic MULTI-TURN conversational situation involving the given participants.

        **
        IMPORTANT FORMAT:
        - Only return JSON
        - JSON MUST contain: { "data": [ { "scenario": "..." }, ... ] }
        - You MUST TRY to generate ${numGoldens} items
        **

        Example of GOOD scenarios (situational descriptions):
        - "During a late afternoon code review session, a junior engineer asks their senior engineer why an async function is inconsistent, leading to a detailed back-and-forth about race conditions."
        - "While preparing for a sprint demo, a senior engineer helps a junior engineer interpret stack traces, prompting a step-by-step explanation."

        Example of BAD scenarios (DO NOT DO):
        - "Why does my async function return inconsistent results?" (This is a prompt)
        - "Explain how to debug race conditions." (Instruction)
        - "What is the freezing point of water?" (Question)

        CRITICAL REQUIREMENTS:
        - Scenario MUST be a narrative description of a SITUATION.
        - Scenario MUST involve these participant roles: ${participantRoles}
        - Scenario MUST align with this conversational task: ${conversationalTask}${formatSection}
        - Scenario MUST feel natural, real-world, and MULTI-TURN.
        - Scenario MUST NOT contain:
            • direct questions
            • instructions
            • tasks
            • explicit prompts
            • standalone facts
        - Scenario MUST be grounded in the meaning of the provided base scenario description.

        You MUST TRY to generate ${numGoldens} high-quality, non-repetitive scenarios.
        **

        Base Scenario Description:
        ${scenario}

        Conversational Task:
        ${conversationalTask}

        Participant Roles:
        ${participantRoles}

        Num Scenarios:
        ${numGoldens}

        JSON:
        `;
}
