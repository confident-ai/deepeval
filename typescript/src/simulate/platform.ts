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
    return (await this.simulate(golden, turns)).userResponse;
  }

  async isComplete(
    golden: ConversationalGolden,
    turns: Turn[],
  ): Promise<boolean> {
    return (await this.simulate(golden, turns)).completed;
  }

  private async simulate(
    golden: ConversationalGolden,
    turns: Turn[],
  ): Promise<SimulateHttpResponse> {
    const response = await this.api.sendRequest(
      HttpMethods.POST,
      Endpoints.SIMULATE_ENDPOINT,
      {
        conversationalGolden: {
          scenario: golden.scenario,
          expectedOutcome: golden.expectedOutcome,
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
