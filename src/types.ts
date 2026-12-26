export type JSONSchema = Record<string, unknown>;

export type ToolPermissionMode = "always_allow" | "needs_approval";

export type ToolHandler = (...args: any[]) => unknown | Promise<unknown>;

export interface ToolDefinition {
  name: string;
  description: string;
  inputSchema: JSONSchema;
  permissionMode: ToolPermissionMode;
  outputSchema?: JSONSchema;
  handler?: ToolHandler;
}

export interface AgentBlitAgentConfig {
  id: string;
  name: string;
  model: string;
  system_prompt: string;
  tools: Array<Record<string, unknown>>;
}

export interface AgentConfig {
  model: string;
  vendor: string;
  llmUrl: string;
  agentblitUrl: string;
  systemPrompt: string;
  contextBudgetTokens: number;
  debug: boolean;
  timeout: number;
  agentId: string;
  sessionId: string;
}

export type ApprovalCallback = (
  toolName: string,
  args: Record<string, unknown>,
  meta?: { toolCallId: string },
) => Promise<boolean>;

/** One user decision needed before the agent loop can continue. */
export type AgentInterrupt = {
  id: string;
  kind: "approval" | "elicitation";
  toolCallId: string;
  toolName: string;
  args: Record<string, unknown>;
  elicitation?: ElicitationRequest;
};

/** Decision that unblocks an {@link AgentInterrupt}. */
export type AgentInterruptDecision =
  | {
      toolCallId: string;
      kind: "approval";
      approved: boolean;
    }
  | {
      toolCallId: string;
      kind: "elicitation";
      result: ElicitationResult;
    };

/**
 * A flat JSON Schema property as defined in the MCP elicitation spec
 * (`requestedSchema.properties[key]`). Only top-level primitive fields are supported —
 * no nesting. A `string` field with `enum` renders as a multiple-choice picker.
 */
export interface ElicitFieldSchema {
  type: "string" | "number" | "integer" | "boolean";
  title?: string;
  description?: string;
  /** When present on a `string` field, the host should render a choice picker. */
  enum?: string[];
  minimum?: number;
  maximum?: number;
  default?: string | number | boolean | string[];
}

/** Mirrors MCP `ElicitRequest.params` (form mode). */
export interface ElicitationRequest {
  /** Human-readable message describing what information is needed. */
  message: string;
  /**
   * Optional JSON Schema subset for the fields to collect.
   * When absent, the host should present a plain confirm/decline prompt.
   */
  requestedSchema?: {
    type: "object";
    properties: Record<string, ElicitFieldSchema>;
    required?: string[];
  };
}

/** Mirrors MCP `ElicitResult`. */
export interface ElicitationResult {
  /** "accept" — user filled the form; "decline" / "cancel" — user refused. */
  action: "accept" | "decline" | "cancel";
  /** Field values, keyed by property name. Present only when `action === "accept"`. */
  content?: Record<string, string | number | boolean | string[]>;
}

/**
 * Called by the SDK when a remote tool (MCP or HTTP connector) requests user
 * input mid-execution. The host application must present the form/picker to
 * the user and resolve with an `ElicitationResult`.
 *
 * Return `{ action: "cancel" }` if no UI is available.
 */
export type ElicitationCallback = (
  toolName: string,
  request: ElicitationRequest,
  meta?: { toolCallId: string; args: Record<string, unknown> },
) => Promise<ElicitationResult>;

/**
 * Sees every tool call before it runs. Return a value to use it as the tool's
 * result (strings as-is, anything else as JSON) and skip the real call;
 * return `undefined` to run the tool normally. Used to mock tools in evals.
 */
export type ToolInterceptor = (call: {
  toolCallId: string;
  toolName: string;
  args: Record<string, unknown>;
}) => unknown | Promise<unknown>;

/**
 * Returns the end user's current access token. Called before every remote tool
 * request, including elicitation retries, so it can refresh an expired token.
 * Return `null`, `undefined` or `""` to send the request without a token.
 */
export type GetAccessToken = () =>
  | string
  | null
  | undefined
  | Promise<string | null | undefined>;

export type SummarizeFn = (messages: ChatMessage[]) => Promise<string>;

export interface OpenAITextContentPart {
  type: "text";
  text: string;
}

export interface OpenAIImageUrlContentPart {
  type: "image_url";
  image_url: {
    url: string;
    detail?: "auto" | "low" | "high" | string;
  };
}

export interface OpenAIFileContentPart {
  type: "file";
  file: {
    file_id?: string;
    file_data?: string;
    filename?: string;
  };
}

export type OpenAIInputContentPart =
  | OpenAITextContentPart
  | OpenAIImageUrlContentPart
  | OpenAIFileContentPart;

export type ChatMessageContent = string | OpenAIInputContentPart[] | null;

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content?: ChatMessageContent;
  tool_call_id?: string;
  tool_calls?: OpenAIToolCall[];
}

export type AgentRunInput =
  | string
  | OpenAIInputContentPart[]
  | {
      content: string | OpenAIInputContentPart[];
    };

export interface OpenAIToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export interface AgentOptions {
  apiKey: string;
  agentblitApiKey: string;
  agentblitUrl?: string;
  /**
   * Supplies the end user's access token. It is sent as `Authorization: Bearer`
   * on remote tool calls. AgentBlit forwards it only to HTTP connectors that have
   * "Send user access token" turned on. If it throws, the tool call fails
   * without being sent.
   */
  getAccessToken?: GetAccessToken;
  /** When set, overrides the model from `GET /api/1.0/agent`. */
  model?: string;
  /** Optional session id used on `/api/1.0/tools/call` and analytics events. */
  sessionId?: string;
  /**
   * Approximate token budget for conversation memory (excluding system prompt).
   * When exceeded, older turns are summarized in place. Default: 100_000.
   */
  contextBudgetTokens?: number;
  debug?: boolean;
  timeout?: number;
  approvalCallback?: ApprovalCallback;
  /**
   * Called when a remote tool requests user input during execution (MCP or HTTP
   * connector elicitation). The host application should present the prompt to the
   * user and return an `ElicitationResult`. When absent, elicitation requests are
   * automatically cancelled so the connector can handle the absent-user case.
   */
  elicitationCallback?: ElicitationCallback;
  /**
   * When true, tool approval and elicitation stop the run instead of waiting on
   * callbacks. {@link Agent.run} / {@link Agent.resume} throw
   * {@link AgentInterruptedError}; call {@link Agent.resume} with decisions to continue.
   * Callbacks are ignored in this mode.
   */
  interruptOnUserInput?: boolean;
  /**
   * Fired after each tool call is written to memory. Hosts that stream a chat UI
   * use this to emit tool parts. Approval and elicitation interrupts are not
   * reported here; they throw {@link AgentInterruptedError} instead.
   */
  onToolActivity?: (activity: AgentToolActivity) => void;
  toolInterceptor?: ToolInterceptor;
  customTools?: ToolHandler[];
  maxToolRounds?: number;
}

/** A tool call that finished and was appended to memory. */
export type AgentToolActivity = {
  type: "tool-result";
  toolCallId: string;
  toolName: string;
  input: unknown;
  output: unknown;
  /** True when the user denied approval and the tool did not run. */
  denied: boolean;
  /**
   * Images from the tool result that the host UI should show (e.g. computer
   * screenshots when `share_with_user` is true). The model still receives
   * images via memory; this is only for the chat surface.
   */
  media?: {
    images: Array<{ mimeType: string; data: string }>;
  };
};

/** Thrown when `interruptOnUserInput` is set and the agent needs a user decision. */
export class AgentInterruptedError extends Error {
  readonly interrupts: AgentInterrupt[];
  /**
   * Results for tool calls in the same batch that finished before this interrupt.
   * `resume()` persists these before rethrowing so they are not executed again.
   */
  completedToolResults?: Map<string, string>;

  constructor(interrupts: AgentInterrupt[]) {
    super(
      interrupts.length === 1
        ? `Agent interrupted: ${interrupts[0]!.kind} required for ${interrupts[0]!.toolName}`
        : `Agent interrupted: ${interrupts.length} user decisions required`,
    );
    this.name = "AgentInterruptedError";
    this.interrupts = interrupts;
  }
}

export interface ToolOptions {
  name?: string;
  description?: string;
  permissionMode?: ToolPermissionMode;
  inputSchema?: JSONSchema;
}
