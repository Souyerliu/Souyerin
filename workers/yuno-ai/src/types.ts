export type SelectionType = "formula" | "text" | "code";

export interface SelectionContext {
  articleTitle?: string;
  sectionHeading?: string;
  selectionType: SelectionType;
  selectedContent: string;
  surroundingText?: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface YunoAskRequest {
  context: SelectionContext;
  messages?: ChatMessage[];
}

export interface RateLimitBinding {
  limit(options: { key: string }): Promise<{ success: boolean }>;
}

export interface Env {
  AI_API_KEY?: string;
  AI_API_BASE?: string;
  AI_MODEL?: string;
  ALLOWED_ORIGINS?: string;
  RATE_LIMIT_MAX_REQUESTS?: string;
  RATE_LIMIT_WINDOW_SECONDS?: string;
  MAX_COMPLETION_TOKENS?: string;
  RATE_LIMITER?: RateLimitBinding;
}

export interface UpstreamMessage {
  role: "system" | "user" | "assistant";
  content: string;
}
