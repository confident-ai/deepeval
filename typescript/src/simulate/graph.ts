import type { ConversationalGolden } from "@/dataset/golden";
import {
  defaultSimulationTemplate,
  type SimulationTemplate,
} from "@/simulate/template";
import { Turn } from "@/test-case";

/** What a node's action can use to write the user's next turn. */
export interface SimulationActionContext {
  turns: Turn[];
  golden: ConversationalGolden;
  lastUserTurn?: Turn;
  lastAssistantTurn?: Turn;
  threadId: string;
  language: string;
  /** Have the simulator model write the turn, with your prompts if given. */
  generateUserInput: (
    template?: Partial<SimulationTemplate>,
  ) => Promise<string>;
}

export type SimulationAction = (
  context: SimulationActionContext,
) => string | Turn | Promise<string | Turn>;

export interface SimulationNodeOptions {
  /** End after this node's turn and the agent's reply to it. */
  terminal?: boolean;
  /** How many times the node can be used, before the simulation ends. */
  maxVisits?: number;
  name?: string;
}

/**
 * One state of the simulated user: what they say in it, and which state each
 * kind of reply takes them to.
 */
export class SimulationNode {
  readonly action: SimulationAction;
  readonly terminal: boolean;
  readonly maxVisits?: number;
  readonly name: string;
  readonly edges: { node: SimulationNode; when: string }[] = [];

  constructor(action: SimulationAction, options: SimulationNodeOptions = {}) {
    if (typeof action !== "function")
      throw new TypeError("'action' must be a function.");
    const { maxVisits } = options;
    if (
      maxVisits !== undefined &&
      !(Number.isInteger(maxVisits) && maxVisits > 0)
    )
      throw new Error("'maxVisits' must be a positive integer.");
    this.action = action;
    this.terminal = options.terminal ?? false;
    this.maxVisits = maxVisits;
    this.name = options.name ?? (action.name || "simulation_node");
  }

  /**
   * Move to `child` when the agent's reply matches `when`, which is described in
   * plain language. Returns `child`.
   */
  addNode(child: SimulationNode, when: string): SimulationNode {
    if (!(child instanceof SimulationNode))
      throw new TypeError("'child' must be a SimulationNode.");
    if (typeof when !== "string" || !when.trim())
      throw new Error("'when' must describe the reply that leads to 'child'.");
    this.edges.push({ node: child, when });
    return child;
  }
}

/** The user the simulator plays by default, as a node of its own. */
export function defaultSimulationNode(
  options: SimulationNodeOptions & {
    template?: Partial<SimulationTemplate>;
  } = {},
): SimulationNode {
  const { template, ...nodeOptions } = options;
  return new SimulationNode(
    ({ generateUserInput }) => generateUserInput(template),
    { name: "default", ...nodeOptions },
  );
}

export function resolveTemplate(
  template: Partial<SimulationTemplate> = {},
): SimulationTemplate {
  return { ...defaultSimulationTemplate, ...template };
}

/** Nodes are given as their index in `nodesOf()`. */
export interface SavedPosition {
  node: number;
  nodeVisits: Record<number, number>;
}

/** Every node that can be reached, breadth first. */
function nodesOf(root: SimulationNode): SimulationNode[] {
  // A Set also visits what's added to it on the way, and each node only once.
  const nodes = new Set([root]);
  for (const { edges } of nodes) edges.forEach(({ node }) => nodes.add(node));
  return [...nodes];
}

/** Where one conversation is in the graph. */
export class GraphPosition {
  private readonly visits = new Map<SimulationNode, number>();
  private node: SimulationNode;

  constructor(private readonly root: SimulationNode) {
    this.node = root;
  }

  /** The position that `save()` returned, in a graph built the same way. */
  static restore(root: SimulationNode, saved: SavedPosition): GraphPosition {
    const nodes = nodesOf(root);
    const nodeAt = (index: number) => {
      const node = nodes[index];
      if (!node)
        throw new Error(
          "This simulation state doesn't match the simulation graph. Use the same graph for every turn of a conversation.",
        );
      return node;
    };
    const position = new GraphPosition(root);
    position.node = nodeAt(saved.node);
    for (const [index, count] of Object.entries(saved.nodeVisits))
      position.visits.set(nodeAt(Number(index)), count);
    return position;
  }

  /** With numbers for the nodes, which mean the same in another process. */
  save(): SavedPosition {
    const nodes = nodesOf(this.root);
    return {
      node: nodes.indexOf(this.node),
      nodeVisits: Object.fromEntries(
        [...this.visits].map(([node, count]) => [nodes.indexOf(node), count]),
      ),
    };
  }

  get current(): SimulationNode {
    return this.node;
  }

  get isExhausted(): boolean {
    const { maxVisits } = this.node;
    return maxVisits !== undefined && this.visitsTo(this.node) >= maxVisits;
  }

  recordVisit(): void {
    this.visits.set(this.node, this.visitsTo(this.node) + 1);
  }

  /** `choice` is the 1-based edge to take. Anything else stays put. */
  follow(choice: number | null | undefined): void {
    const edge = choice ? this.node.edges[choice - 1] : undefined;
    if (edge) this.node = edge.node;
  }

  private visitsTo(node: SimulationNode): number {
    return this.visits.get(node) ?? 0;
  }
}

export function toUserTurn(result: unknown, node: SimulationNode): Turn {
  if (typeof result === "string")
    return new Turn({ role: "user", content: result });
  if (!(result instanceof Turn))
    throw new TypeError(
      `SimulationNode '${node.name}' must return a string or a Turn.`,
    );
  if (result.role !== "user")
    throw new TypeError(
      `SimulationNode '${node.name}' returned a Turn with the role '${result.role}'. It has to be 'user'.`,
    );
  return result;
}
