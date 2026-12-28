import type { AnyTestCase } from "@/evaluate/types";
import {
  ConversationalTestCase,
  ToolCallType,
  type MCPServer,
  type ToolCall,
} from "@/test-case";
import { validateMcpServers } from "@/test-case/mcp";

/**
 * Gives `servers` to the test cases that have none of their own, and marks the
 * tool calls that went to an MCP server's tool.
 */
export function processMcpServers(
  testCases: AnyTestCase[],
  servers: MCPServer[] = [],
): void {
  validateMcpServers(servers);
  for (const testCase of testCases) {
    const own = testCase.mcpServers?.length ? testCase.mcpServers : servers;
    if (own.length === 0) continue;
    testCase.mcpServers = own;
    const names = new Set(
      own.flatMap(({ availableTools }) =>
        (availableTools ?? []).map(({ name }) => name),
      ),
    );
    const toolCalls: (ToolCall[] | undefined)[] =
      testCase instanceof ConversationalTestCase
        ? testCase.turns.map(({ toolsCalled }) => toolsCalled)
        : [testCase.toolsCalled, testCase.expectedTools];
    for (const toolCall of toolCalls.flatMap((calls) => calls ?? []))
      if (names.has(toolCall.name)) toolCall.type = ToolCallType.MCP;
  }
}
