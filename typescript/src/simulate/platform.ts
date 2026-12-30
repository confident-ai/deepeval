import { Api, Endpoints, HttpMethods } from "@/confident/api";
import type { ConversationalGolden } from "@/dataset/golden";
import type { Turn } from "@/test-case";
import { retrievedTexts } from "@/test-case/llm-test-case";

export interface SimulateHttpResponse {
  userResponse: string;
  completed: boolean;
  [key: string]: any;
}

/** The API has no field for a persona's name and details, only this text. */
function describeUser(golden: ConversationalGolden): string | undefined {
  const { persona } = golden;
  return persona && (persona.name || persona.metadata)
    ? persona.describe()
    : golden.userDescription;
}

/** Has Confident AI play the user, which needs no model key. */
export class PlatformUser {
  private readonly api = new Api();

  constructor(private readonly projectId?: string) {}

  async nextInput(
    golden: ConversationalGolden,
    turns: Turn[],
  ): Promise<string> {
    // With an outcome that has been met, Confident AI writes no new message, and
    // answers with the user's last one again.
    const { userResponse } = await this.simulate(golden, turns);
    return userResponse;
  }

  async isComplete(
    golden: ConversationalGolden,
    turns: Turn[],
  ): Promise<boolean> {
    const { completed, userResponse } = await this.simulate(
      golden,
      turns,
      golden.expectedOutcome,
    );
    // It judges `completed` without the agent's last reply, so an outcome that
    // reply met only shows in the user having nothing new to say.
    const lastInput = turns.filter(({ role }) => role === "user").at(-1);
    return completed || (!!lastInput && userResponse === lastInput.content);
  }

  private async simulate(
    golden: ConversationalGolden,
    turns: Turn[],
    expectedOutcome?: string,
  ): Promise<SimulateHttpResponse> {
    const response = await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.SIMULATE_ENDPOINT,
      {
        conversationalGolden: {
          scenario: golden.scenario,
          expectedOutcome,
          userDescription: describeUser(golden),
          turns: turns.map((turn) => ({
            role: turn.role,
            content: turn.content,
            userId: turn.userId,
            retrievalContext: retrievedTexts(turn.retrievalContext),
            toolsCalled: turn.toolsCalled,
          })),
        },
      },
      undefined,
      undefined,
      undefined,
      this.projectId,
    );
    return response.data;
  }
}
