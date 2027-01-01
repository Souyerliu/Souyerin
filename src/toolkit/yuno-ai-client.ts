import type { YunoSelectionContext } from "./yuno-ai-extract";

export interface YunoChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface YunoAskOptions {
  endpoint: string;
  context: YunoSelectionContext;
  messages?: YunoChatMessage[];
  signal?: AbortSignal;
  onDelta: (delta: string) => void;
  fetchImpl?: typeof fetch;
}

export class YunoApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "YunoApiError";
    this.status = status;
  }
}

export const DEFAULT_YUNO_AI_ENDPOINT = "https://yuno-ai.souyerin.top/api/yuno-ask";

/**
 * 向 Cloudflare Worker 发起流式问答请求，并逐段回调文本增量。
 */
export async function askYunoStream(options: YunoAskOptions): Promise<string> {
  const fetchFn = options.fetchImpl ?? fetch;

  const response = await fetchFn(options.endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      context: options.context,
      messages: options.messages,
    }),
    signal: options.signal,
  });

  if (!response.ok) {
    let errorMessage = "请求失败，稍后再试一次吧。";
    try {
      const payload = (await response.json()) as { error?: string };
      if (payload.error) errorMessage = payload.error;
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new YunoApiError(errorMessage, response.status);
  }

  if (!response.body) {
    throw new YunoApiError("服务端没有返回流式响应。", 502);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let fullText = "";

  const processLine = (rawLine: string) => {
    const line = rawLine.trim();
    if (!line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return;

    let parsed: { delta?: string; error?: string };
    try {
      parsed = JSON.parse(payload) as { delta?: string; error?: string };
    } catch {
      return;
    }

    if (parsed.error) {
      throw new YunoApiError(parsed.error, 502);
    }
    if (typeof parsed.delta === "string" && parsed.delta.length > 0) {
      fullText += parsed.delta;
      options.onDelta(parsed.delta);
    }
  };

  try {
    while (true) {
      // oxlint-disable-next-line no-await-in-loop -- SSE stream chunks must be read sequentially
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let newlineIndex = buffer.indexOf("\n");
      while (newlineIndex !== -1) {
        const line = buffer.slice(0, newlineIndex);
        buffer = buffer.slice(newlineIndex + 1);
        processLine(line);
        newlineIndex = buffer.indexOf("\n");
      }
    }

    buffer += decoder.decode();
    if (buffer.trim().length > 0) {
      processLine(buffer);
    }
  } finally {
    reader.releaseLock();
  }

  return fullText;
}
