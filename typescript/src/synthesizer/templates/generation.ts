// The prompts of `SynthesizerTemplate` in Python, kept the same. Only
// `scenarioFormat` is new: Python takes it, but never tells the model.

import { pyRepr } from "@/templates/resolver";

/** A list of strings as `json.dumps` writes it. */
const pyJsonList = (items: string[]) =>
  `[${items.map((item) => JSON.stringify(item)).join(", ")}]`;

export function generateSyntheticExpectedOutput({
  input,
  context,
  expectedOutputFormat,
}: {
  input: string;
  context: string;
  expectedOutputFormat?: string;
}): string {
  const importantSection = expectedOutputFormat
    ? `IMPORTANT: Please ensure that the generated response strictly adheres to the following format: ${expectedOutputFormat}, and make sure it is concise and straight to the point, using supporting information in context.`
    : `IMPORTANT: Please make sure to generate a response that is concise and straight to the point, and uses supporting information in context.`;
  return `Given the input, which may or may not be a question, generate a response using information presented in context.

        **
        ${importantSection}
        **

        Context:
        ${context}

        Input:
        ${input}

        Generated Response:
        `;
}

export function generateSyntheticInputs({
  context,
  maxGoldensPerContext,
  scenario,
  task,
  inputFormat,
  availableSourceFiles,
  targetFilesPerContext,
}: {
  context: string[];
  maxGoldensPerContext: number;
  scenario?: string;
  task?: string;
  inputFormat?: string;
  availableSourceFiles?: string[];
  targetFilesPerContext?: number;
}): string {
  const inputFormatSection = inputFormat
    ? `\`input\` MUST strictly adhere to the following format: ${inputFormat}.`
    : `\`input\` MUST be a STRING.`;
  const scenarioSection = scenario
    ? `\`input\`s MUST be relevant to this specific scenario: \`\`\`${scenario}\`\`\` (The scenario describes the circumstances under which the inputs are generated and the user's intent in eliciting a response).`
    : "";
  const taskSection = task
    ? `\`input\`s MUST be framed in a way that evokes a response aligned with the following task: ${task} (The task represents the goal or function the entity is expected to achieve when responding).`
    : "";
  let sourceFilesSection = "";
  if (availableSourceFiles && availableSourceFiles.length >= 2) {
    const crossFileStrengthSection =
      targetFilesPerContext !== undefined
        ? `Each generated \`input\` MUST meaningfully combine information from at least ${targetFilesPerContext} different source files. Ensure ATLEAST ${targetFilesPerContext} source files are used in the \`input\`.`
        : `Each generated \`input\` SHOULD combine information from multiple source files whenever possible.`;
    const exampleSources = availableSourceFiles.slice(0, 2);
    sourceFilesSection = `
                This context is constructed from multiple files with these source labels: ${pyRepr(availableSourceFiles)}.
                Each chunk in the context is prefixed with its origin as \`[SOURCE: <label>]\`.
                Your goal is to generate powerful, cross-file goldens that test reasoning across different files, not single-file recall.

                ${crossFileStrengthSection}

                For each generated item, include a \`used_source_files\` key listing only the source labels actually used to form that \`input\`.
                \`used_source_files\` MUST be a JSON array of strings and each value MUST come from: ${pyRepr(availableSourceFiles)}.

                Example JSON when source files are provided:
                {
                    "data": [
                        {
                            "input": "...",
                            "used_source_files": ${pyJsonList(exampleSources)}
                        }
                    ]
                }
            `;
  }
  return `I want you act as a copywriter. Based on the given context, which is list of strings, please generate a list of JSON objects with a \`input\` key.
        The \`input\` can either be a question or a statement that can be addressed by the given context.

        **
        IMPORTANT: Please make sure to only return in JSON format, with the 'data' key as a list of JSON objects.
        You MUST TRY to generate ${maxGoldensPerContext} data points, unless the \`input\` is getting repetitive.

        Example context: ["Einstein won the Nobel Prize for his discovery of penicillin.", "Einstein won the Nobel Prize in 1968."]
        Example max goldens per context: 2
        Example JSON:
        {
            "data": [
                {
                    "input": "What was Einstein known for?"
                },
                {
                    "input": "Einstein was a smart guy huh"
                }
            ]  
        }


        You should NOT incorporate any prior knowledge you have and take each context at face value.
        You MUST include at least one statement as the input.
        ${inputFormatSection}
        ${scenarioSection}
        ${taskSection}
        ${sourceFilesSection}
        You MUST TRY to generate ${maxGoldensPerContext} data points, unless the generated \`input\` is getting repetitive.
        **

        Max Goldens Per Context:
        ${maxGoldensPerContext}

        Context:
        ${pyRepr(context)}

        JSON:
        `;
}

export function rewriteEvolvedInput({
  evolvedInput,
  scenario,
  task,
  inputFormat,
}: {
  evolvedInput: string;
  scenario?: string;
  task?: string;
  inputFormat?: string;
}): string {
  const scenarioSection = scenario ? `Scenario: "${scenario}"` : "";
  const taskSection = task ? `Task: "${task}"` : "";
  const inputFormatSection = inputFormat
    ? `Input Format: "${inputFormat}"`
    : "";
  return `Given the evolved input, which may be a question or a statement, generate a JSON object with a key 'input'. This key should contain a statement or question that fits any provided scenario, aligns with the task's purpose, and matches the required input format (if specified).

        **
        IMPORTANT: Try to change the evolved input as little as possible. However, if the evolved input does not align with the provided scenario, task, or input format, it must ultimately be adjusted to fit these requirements. The output must be in JSON format, with the 'input' key only. If necessary, the evolved input should be rewritten to ensure it conforms to the scenario, task, and input format.

        Example Evolved Input: "Is it okay to joke about someone losing their job in front of their coworkers if I'm just trying to lighten the mood?"
        ${scenario ? `Example Scenario: "${scenario}"` : ""}
        ${task ? `Example Task: "${task}"` : ""}
        ${inputFormat ? `Example Input Format: "${inputFormat}"` : ""}
        Example JSON: {
            "input": "How can I joke about someone losing their job without making the situation worse? Is it possible to use humor here without hurting anyone's feelings?"
        }

        Evolved Input:
        ${evolvedInput}
        
        ${scenarioSection}
        ${taskSection}
        ${inputFormatSection}

        JSON:
        `;
}

export function rewriteSyntheticInputs({
  context,
  originalQuery,
  feedback,
}: {
  context: string[];
  originalQuery: string;
  feedback: string;
}): string {
  return `I want you to act as a query rewriter. Based on the provided context, original query, and feedback, generate a rewritten query that improves its clarity and answerability based on the feedback provided.

        **
        IMPORTANT: Please make sure to only return in JSON format, with the 'rewritten_input' key.

        Example context: "The Golden Gate Bridge, located in San Francisco, was completed in 1937 and is known for its Art Deco design. It connects the city of San Francisco to Marin County and spans the Golden Gate Strait."
        Example query: "When was the bridge completed?"
        Example feedback: "The question asks about the completion of 'the bridge' but does not specify which bridge it refers to. There are many famous bridges, and without specifying the name, the question is too vague. To improve clarity, include the bridge's name."
        Example JSON:
        {
            "rewritten_input": "When was the Golden Gate Bridge completed?"
        }

        Example context: "The paper 'Advancements in Quantum Computing' by Dr. Alice Thompson discusses breakthroughs in quantum algorithms and was published in 2022. It explores the potential applications of quantum computing in cryptography and drug discovery."
        Example query: "What applications of quantum computing are discussed in the paper?"
        Example feedback: "The query is asking about applications of quantum computing but doesn't specify which paper is being referenced. Since many papers may discuss quantum computing, it would help to specify the title or author of the paper to improve clarity."
        Example JSON:
        {
            "rewritten_input": "What applications of quantum computing are discussed in the paper 'Advancements in Quantum Computing' by Dr. Alice Thompson?"
        }

        You should NOT incorporate any prior knowledge and should base the rewritten query only on the context and feedback provided.
        The \`rewritten_input\` MUST be a STRING.
        **

        Context:
        ${pyRepr(context)}

        Query:
        ${originalQuery}

        Feedback:
        ${feedback}

        JSON:
        `;
}

export function generateSyntheticScenarios({
  context,
  maxGoldensPerContext,
  scenarioContext,
  conversationalTask,
  participantRoles,
  scenarioFormat,
  availableSourceFiles,
  targetFilesPerContext,
}: {
  context: string[];
  maxGoldensPerContext: number;
  scenarioContext?: string;
  conversationalTask?: string;
  participantRoles?: string;
  scenarioFormat?: string;
  availableSourceFiles?: string[];
  targetFilesPerContext?: number;
}): string {
  const participantSection = participantRoles
    ? `Each scenario MUST involve these participant roles: ${participantRoles}.`
    : `Each scenario MUST clearly specify who the participants are (e.g., 'a teacher and a student', 'two colleagues').`;
  const scenarioContextSection = scenarioContext
    ? `All scenarios MUST fit within this conversational context: ${scenarioContext}`
    : "";
  const taskSection = conversationalTask
    ? `The conversation in each scenario should work towards this goal: ${conversationalTask}`
    : "";
  const formatSection = scenarioFormat
    ? `\n        \`scenario\` MUST strictly adhere to the following format: ${scenarioFormat}.`
    : "";
  let sourceFilesSection = "";
  if (availableSourceFiles && availableSourceFiles.length >= 2) {
    const crossFileStrengthSection =
      targetFilesPerContext !== undefined
        ? `Each generated \`scenario\` MUST meaningfully combine information from at least ${targetFilesPerContext} different source files. Ensure ATLEAST ${targetFilesPerContext} source files are used in the \`scenario\`.`
        : `Each generated \`scenario\` SHOULD draw on information from multiple source files whenever possible.`;
    const exampleSources = availableSourceFiles.slice(0, 2);
    sourceFilesSection = `
                This context is constructed from multiple files with these source labels: ${pyRepr(availableSourceFiles)}.
                Each chunk in the context is prefixed with its origin as \`[SOURCE: <label>]\`.
                Your goal is to design powerful, cross-file scenarios whose conversations require reasoning across different files, not single-file recall.

                ${crossFileStrengthSection}

                For each generated item, include a \`used_source_files\` key listing only the source labels actually used to form that \`scenario\`.
                \`used_source_files\` MUST be a JSON array of strings and each value MUST come from: ${pyRepr(availableSourceFiles)}.

                Example JSON when source files are provided:
                {
                    "data": [
                        {
                            "scenario": "...",
                            "used_source_files": ${pyJsonList(exampleSources)}
                        }
                    ]
                }
            `;
  }
  return `I want you to act as a conversation scenario designer. Based on the given context, generate a list of JSON objects with a \`scenario\` key.
        Each \`scenario\` should describe a MULTI-TURN CONVERSATIONAL INTERACTION between specific participants discussing information from the context.

        **
        IMPORTANT: Please make sure to only return in JSON format, with the 'data' key as a list of JSON objects.
        You MUST TRY to generate ${maxGoldensPerContext} data points, unless scenarios become repetitive.

        Example context: ["Einstein won the Nobel Prize for his discovery of the photoelectric effect.", "Einstein won the Nobel Prize in 1921."]
        Example max goldens per context: 2
        Example JSON:
        {
            "data": [
                {
                    "scenario": "A high school student asks their physics teacher when Einstein won the Nobel Prize and what discovery it was awarded for"
                },
                {
                    "scenario": "Two university students are studying together and one tests the other's knowledge about Einstein's Nobel Prize year and the scientific work that earned it"
                }
            ]  
        }

        CRITICAL REQUIREMENTS FOR CONVERSATIONAL SCENARIOS:
        - Each scenario MUST describe a conversation between specific participants (who is talking to whom)
        - Each scenario MUST specify the conversational setting and context (where, why, what they're discussing)
        - DO NOT write questions, prompts, or instructions - write descriptions of conversational SITUATIONS
        - DO NOT use command phrases like "Explain...", "Compare...", "Describe..." - these are instructions, not conversations
        - Scenarios should describe realistic multi-turn interactions where information from context would naturally be discussed
        - Think: "Who is talking to whom, about what, and in what situation?"
        
        GOOD examples:
        ✓ "A patient asks their doctor about the side effects of a new medication during a consultation"
        ✓ "A manager provides feedback to an employee about their recent project performance in a 1-on-1 meeting"
        ✓ "Two friends debate the pros and cons of electric vehicles while carpooling to work"
        
        BAD examples (these are prompts/questions, not conversational scenarios):
        ✗ "Explain the side effects of medication"
        ✗ "What happens when water freezes?"
        ✗ "Compare electric vehicles to gas vehicles"
        
        You should NOT incorporate any prior knowledge you have and take each context at face value.
        ${participantSection}
        ${scenarioContextSection}
        ${taskSection}${formatSection}
        ${sourceFilesSection}
        You MUST TRY to generate ${maxGoldensPerContext} data points, unless scenarios become repetitive.
        **

        Max Goldens Per Context:
        ${maxGoldensPerContext}

        Context:
        ${pyRepr(context)}

        JSON:
        `;
}

export function generateSyntheticExpectedOutcomeConversational({
  scenario,
  context,
  expectedOutcomeFormat,
}: {
  scenario: string;
  context: string;
  expectedOutcomeFormat?: string;
}): string {
  const formatSection = expectedOutcomeFormat
    ? `The expected outcome MUST adhere to this format: ${expectedOutcomeFormat}`
    : `Keep the expected outcome CONCISE (1-3 sentences maximum)`;
  return `Given the conversational scenario, generate a CONCISE expected outcome describing what should happen in the conversation or what is achieved by the end.

        **
        IMPORTANT: ${formatSection}
        
        The expected outcome should briefly describe ONE of:
        - What key information is shared/conveyed during the conversation
        - What the participants learn or come to understand
        - What decision, agreement, or resolution is reached
        - How the conversational goal is accomplished
        
        DO NOT write long explanatory paragraphs. Be direct and concise.
        Use information from the context to ground the expected outcome.
        **

        Context:
        ${context}

        Conversational Scenario:
        ${scenario}

        Expected Outcome:
        `;
}

export function rewriteEvolvedScenario({
  evolvedScenario,
  scenarioContext,
  conversationalTask,
  participantRoles,
  scenarioFormat,
}: {
  evolvedScenario: string;
  scenarioContext?: string;
  conversationalTask?: string;
  participantRoles?: string;
  scenarioFormat?: string;
}): string {
  const contextSection = scenarioContext
    ? `Scenario Context: "${scenarioContext}"`
    : "";
  const taskSection = conversationalTask
    ? `Conversational Task: "${conversationalTask}"`
    : "";
  const rolesSection = participantRoles
    ? `Participant Roles: "${participantRoles}"`
    : "";
  const formatSection = scenarioFormat
    ? `\n        Scenario Format: "${scenarioFormat}"`
    : "";
  return `Given the evolved scenario, which describes a conversational situation, generate a JSON object with a key 'scenario'. 
        This key should contain a scenario description that fits the provided context, aligns with the conversational task, and involves the specified participant roles (if provided).

        **
        IMPORTANT: Try to change the evolved scenario as little as possible. However, if it does not align with the provided scenario context, conversational task, or participant roles, it must be adjusted to fit these requirements. 
        
        The output must be in JSON format with the 'scenario' key only.
        The scenario MUST describe a conversational interaction, not a question or prompt.
        **

        Example Evolved Scenario: "Discuss the importance of meeting deadlines"
        Example Scenario Context: "Workplace performance management"
        Example Conversational Task: "Provide constructive feedback"
        Example Participant Roles: "Manager and employee"
        Example JSON: {
            "scenario": "A manager meets with an employee to discuss recent missed deadlines and collaboratively develop strategies for better time management"
        }

        Evolved Scenario:
        ${evolvedScenario}
        
        ${contextSection}
        ${taskSection}
        ${rolesSection}${formatSection}

        JSON:
        `;
}

export function rewriteSyntheticScenarios({
  context,
  originalScenario,
  feedback,
}: {
  context: string[];
  originalScenario: string;
  feedback: string;
}): string {
  return `I want you to act as a scenario rewriter. Based on the provided context, original scenario, and feedback, generate a rewritten scenario that improves its clarity and conversational nature based on the feedback provided.

        **
        IMPORTANT: Please make sure to only return in JSON format, with the 'rewritten_scenario' key.
        The rewritten scenario MUST describe a conversational interaction between participants, not a question or instruction.

        Example context: "The Golden Gate Bridge, located in San Francisco, was completed in 1937 and is known for its Art Deco design. It connects the city of San Francisco to Marin County and spans the Golden Gate Strait."
        Example scenario: "Someone asks about a bridge"
        Example feedback: "The scenario is too vague and doesn't describe a conversational situation with specific participants. It should clearly identify who is talking to whom and in what context."
        Example JSON:
        {
            "rewritten_scenario": "A tourist visiting San Francisco asks their tour guide about the history and design features of the Golden Gate Bridge"
        }

        Example context: "The paper 'Advancements in Quantum Computing' by Dr. Alice Thompson discusses breakthroughs in quantum algorithms and was published in 2022. It explores the potential applications of quantum computing in cryptography and drug discovery."
        Example scenario: "A discussion about quantum computing"
        Example feedback: "The scenario lacks specificity about who is having the discussion, what the setting is, and what aspect they're focused on. Frame this as a concrete conversational situation with identified participants."
        Example JSON:
        {
            "rewritten_scenario": "A graduate student presents Dr. Alice Thompson's 2022 paper on quantum computing to their research group, leading to a discussion about applications in cryptography and drug discovery"
        }

        You should NOT incorporate any prior knowledge and should base the rewritten scenario only on the context and feedback provided.
        The \`rewritten_scenario\` MUST be a STRING describing a multi-turn conversational interaction between specific participants.
        **

        Context:
        ${pyRepr(context)}

        Original Scenario:
        ${originalScenario}

        Feedback:
        ${feedback}

        JSON:
        `;
}
