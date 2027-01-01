import { buildCorsHeaders, isOriginAllowed, parseAllowedOrigins } from "./cors.ts";
import { buildUpstreamMessages, validateAskRequest } from "./prompt.ts";
import { checkRateLimit } from "./rate-limit.ts";
import type { Env } from "./types.ts";

const DEFAULT_API_BASE = "https://api.deepseek.com/v1";
const DEFAULT_MODEL = "deepseek-flash";
const DEFAULT_MAX_TOKENS = 1024;
const UPSTREAM_TIMEOUT_MS = 30_000;

function jsonResponse(
  body: Record<string, unknown>,
  status: number,
  corsHeaders: Headers,
  extraHeaders?: Record<string, string>,
): Response {
  const headers = new Headers(corsHeaders);
  headers.set("Content-Type", "application/json; charset=utf-8");
  if (extraHeaders) {
    for (const [key, value] of Object.entries(extraHeaders)) {
      headers.set(key, value);
    }
  }
  return new Response(JSON.stringify(body), { status, headers });
}

interface UpstreamDeltaPayload {
  choices?: Array<{
    delta?: {
      content?: string | null;
    };
  }>;
}

/**
 * 将上游 OpenAI 兼容 SSE 流归一化为：
 * - `data: {"delta":"..."}\n\n`
 * - `data: [DONE]\n\n`
 */
export function createNormalizedSseStream(
  upstreamBody: ReadableStream<Uint8Array>,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();

  return new ReadableStream<Uint8Array>({
    async start(controller) {
      const reader = upstreamBody.getReader();
      let buffer = "";
      let sentDone = false;

      const emitDone = () => {
        if (sentDone) return;
        sentDone = true;
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      };

      const processLine = (rawLine: string) => {
        const line = rawLine.trim();
        if (!line || !line.startsWith("data:")) return;
        const data = line.slice(5).trim();
        if (!data) return;
        if (data === "[DONE]") {
          emitDone();
          return;
        }
        try {
          const parsed = JSON.parse(data) as UpstreamDeltaPayload;
          const content = parsed.choices?.[0]?.delta?.content;
          if (typeof content === "string" && content.length > 0) {
            controller.enqueue(encoder.encode(`data: ${JSON.stringify({ delta: content })}\n\n`));
          }
        } catch {
          // 忽略非 JSON 心跳或注释片段
        }
      };

      try {
        while (true) {
          // oxlint-disable-next-line no-await-in-loop -- stream chunks must be read sequentially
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
        emitDone();
        controller.close();
      } catch {
        controller.enqueue(
          encoder.encode(`data: ${JSON.stringify({ error: "连接中断了，稍后再试一次吧。" })}\n\n`),
        );
        emitDone();
        controller.close();
      } finally {
        reader.releaseLock();
      }
    },
  });
}

function resolveUpstreamUrl(apiBase?: string): string {
  const base = (apiBase?.trim() || DEFAULT_API_BASE).replace(/\/+$/, "");
  return base.endsWith("/chat/completions") ? base : `${base}/chat/completions`;
}

function resolveMaxTokens(raw?: string): number {
  const parsed = Number.parseInt(raw ?? "", 10);
  if (!Number.isFinite(parsed) || parsed <= 0) return DEFAULT_MAX_TOKENS;
  return Math.min(parsed, 2048);
}

export async function handleRequest(
  request: Request,
  env: Env,
  fetchImpl: typeof fetch = fetch,
): Promise<Response> {
  const url = new URL(request.url);
  const origin = request.headers.get("Origin");
  const allowedOrigins = parseAllowedOrigins(env.ALLOWED_ORIGINS);
  const corsHeaders = buildCorsHeaders(origin, allowedOrigins);

  if (url.pathname === "/health" && request.method === "GET") {
    return jsonResponse(
      { ok: true, model: env.AI_MODEL?.trim() || DEFAULT_MODEL },
      200,
      corsHeaders,
    );
  }

  if (url.pathname !== "/api/yuno-ask") {
    return jsonResponse({ error: "Not Found" }, 404, corsHeaders);
  }

  if (request.method === "OPTIONS") {
    if (!isOriginAllowed(origin, allowedOrigins)) {
      return new Response(null, { status: 403, headers: corsHeaders });
    }
    return new Response(null, { status: 204, headers: corsHeaders });
  }

  if (request.method !== "POST") {
    return jsonResponse({ error: "Method Not Allowed" }, 405, corsHeaders);
  }

  if (!isOriginAllowed(origin, allowedOrigins)) {
    return jsonResponse({ error: "未授权的来源域名。" }, 403, corsHeaders);
  }

  const rateLimit = await checkRateLimit(request, env);
  if (!rateLimit.allowed) {
    return jsonResponse(
      { error: "提问太快了……先喘口气，过一会儿再问我吧。" },
      429,
      corsHeaders,
      { "Retry-After": String(rateLimit.retryAfterSeconds) },
    );
  }

  const apiKey = env.AI_API_KEY?.trim();
  if (!apiKey) {
    return jsonResponse(
      { error: "服务端还没有配置 AI_API_KEY。" },
      500,
      corsHeaders,
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ error: "请求体不是合法的 JSON。" }, 400, corsHeaders);
  }

  const validation = validateAskRequest(body);
  if (!validation.ok) {
    return jsonResponse({ error: validation.error }, 400, corsHeaders);
  }

  const upstreamMessages = buildUpstreamMessages(
    validation.data.context,
    validation.data.messages,
  );
  const upstreamUrl = resolveUpstreamUrl(env.AI_API_BASE);
  const model = env.AI_MODEL?.trim() || DEFAULT_MODEL;

  let upstreamResponse: Response;
  try {
    upstreamResponse = await fetchImpl(upstreamUrl, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages: upstreamMessages,
        stream: true,
        temperature: 0.7,
        max_tokens: resolveMaxTokens(env.MAX_COMPLETION_TOKENS),
      }),
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
  } catch {
    return jsonResponse(
      { error: "上游模型暂时连不上……等一下再试试吧。" },
      502,
      corsHeaders,
    );
  }

  if (!upstreamResponse.ok || !upstreamResponse.body) {
    return jsonResponse(
      {
        error: "模型接口返回异常，请稍后再试。",
        upstreamStatus: upstreamResponse.status,
      },
      upstreamResponse.status === 429 ? 429 : 502,
      corsHeaders,
    );
  }

  const streamHeaders = new Headers(corsHeaders);
  streamHeaders.set("Content-Type", "text/event-stream; charset=utf-8");
  streamHeaders.set("Cache-Control", "no-cache, no-transform");

  return new Response(createNormalizedSseStream(upstreamResponse.body), {
    status: 200,
    headers: streamHeaders,
  });
}

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    return handleRequest(request, env);
  },
};
