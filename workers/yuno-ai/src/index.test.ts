import { beforeEach, describe, expect, it } from "vitest";
import { handleRequest } from "./index.ts";
import { LIMITS, buildUpstreamMessages, validateAskRequest } from "./prompt.ts";
import { clearMemoryRateLimiter } from "./rate-limit.ts";
import type { Env } from "./types.ts";

const BASE_ENV: Env = {
  AI_API_KEY: "test-secret-key",
  AI_API_BASE: "https://api.deepseek.com/v1",
  AI_MODEL: "deepseek-flash",
  ALLOWED_ORIGINS: "https://souyerin.top,http://localhost:4321",
  RATE_LIMIT_MAX_REQUESTS: "3",
  RATE_LIMIT_WINDOW_SECONDS: "60",
  MAX_COMPLETION_TOKENS: "512",
};

function makeSseStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

function makeAskRequest(
  body: unknown,
  options: { origin?: string; ip?: string; method?: string } = {},
): Request {
  const headers = new Headers({ "Content-Type": "application/json" });
  if (options.origin !== undefined) {
    if (options.origin) headers.set("Origin", options.origin);
  } else {
    headers.set("Origin", "https://souyerin.top");
  }
  if (options.ip) {
    headers.set("CF-Connecting-IP", options.ip);
  }
  return new Request("https://yuno-ai.souyerin.top/api/yuno-ask", {
    method: options.method ?? "POST",
    headers,
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
}

describe("yuno-ai worker", () => {
  beforeEach(() => {
    clearMemoryRateLimiter();
  });

  it("responds to /health", async () => {
    const res = await handleRequest(
      new Request("https://yuno-ai.souyerin.top/health"),
      BASE_ENV,
    );
    expect(res.status).toBe(200);
    const data = (await res.json()) as { ok: boolean; model: string };
    expect(data).toEqual({ ok: true, model: "deepseek-flash" });
  });

  it("blocks disallowed origins on OPTIONS and POST", async () => {
    const optRes = await handleRequest(
      new Request("https://yuno-ai.souyerin.top/api/yuno-ask", {
        method: "OPTIONS",
        headers: { Origin: "https://evil.example" },
      }),
      BASE_ENV,
    );
    expect(optRes.status).toBe(403);

    const postRes = await handleRequest(
      makeAskRequest(
        { context: { selectionType: "text", selectedContent: "测试" } },
        { origin: "https://evil.example" },
      ),
      BASE_ENV,
    );
    expect(postRes.status).toBe(403);
  });

  it("allows whitelisted origin on OPTIONS preflight", async () => {
    const res = await handleRequest(
      new Request("https://yuno-ai.souyerin.top/api/yuno-ask", {
        method: "OPTIONS",
        headers: { Origin: "https://souyerin.top" },
      }),
      BASE_ENV,
    );
    expect(res.status).toBe(204);
    expect(res.headers.get("Access-Control-Allow-Origin")).toBe("https://souyerin.top");
  });

  it("validates selection context and message limits", () => {
    expect(validateAskRequest(null).ok).toBe(false);
    expect(
      validateAskRequest({ context: { selectionType: "image", selectedContent: "x" } }).ok,
    ).toBe(false);
    expect(
      validateAskRequest({
        context: {
          selectionType: "text",
          selectedContent: "a".repeat(LIMITS.maxSelectedContentChars + 1),
        },
      }).ok,
    ).toBe(false);
    expect(
      validateAskRequest({
        context: { selectionType: "formula", selectedContent: "E = mc^2" },
        messages: [{ role: "assistant", content: "only assistant" }],
      }).ok,
    ).toBe(false);

    const valid = validateAskRequest({
      context: {
        articleTitle: "概率论笔记",
        sectionHeading: "贝叶斯公式",
        selectionType: "formula",
        selectedContent: "P(A|B) = \\frac{P(B|A)P(A)}{P(B)}",
      },
    });
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      const upstream = buildUpstreamMessages(valid.data.context, valid.data.messages);
      expect(upstream[0]?.role).toBe("system");
      expect(upstream[0]?.content).toContain("千石由乃");
      expect(upstream[1]?.content).toContain("P(A|B)");
      expect(upstream[2]?.role).toBe("user");
    }
  });

  it("streams normalized SSE deltas and forwards follow-up history", async () => {
    let capturedUrl = "";
    let capturedBody: Record<string, unknown> | undefined;

    const mockFetch: typeof fetch = async (input, init) => {
      capturedUrl = String(input);
      capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        makeSseStream([
          'data: {"choices":[{"delta":{"content":"嗯，这个公式"}}]}\n\n',
          'data: {"choices":[{"delta":{"content":"表示条件概率。"}}]}\n\n',
          "data: [DONE]\n\n",
        ]),
        {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        },
      );
    };

    const res = await handleRequest(
      makeAskRequest(
        {
          context: {
            articleTitle: "概率论笔记",
            selectionType: "formula",
            selectedContent: "P(A|B)",
          },
          messages: [
            { role: "user", content: "解释一下" },
            { role: "assistant", content: "这是条件概率。" },
            { role: "user", content: "能举个例子吗？" },
          ],
        },
        { ip: "203.0.113.10" },
      ),
      BASE_ENV,
      mockFetch,
    );

    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toContain("text/event-stream");
    expect(res.headers.get("Access-Control-Allow-Origin")).toBe("https://souyerin.top");
    expect(capturedUrl).toBe("https://api.deepseek.com/v1/chat/completions");
    expect(capturedBody?.model).toBe("deepseek-flash");
    expect(capturedBody?.stream).toBe(true);

    const text = await res.text();
    expect(text).toContain('data: {"delta":"嗯，这个公式"}\n\n');
    expect(text).toContain('data: {"delta":"表示条件概率。"}\n\n');
    expect(text).toContain("data: [DONE]\n\n");
  });

  it("enforces per-IP rate limiting", async () => {
    const mockFetch: typeof fetch = async () =>
      new Response(makeSseStream(["data: [DONE]\n\n"]), {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });

    for (let i = 0; i < 3; i += 1) {
      // oxlint-disable-next-line no-await-in-loop -- rate limit requests must run sequentially
      const okRes = await handleRequest(
        makeAskRequest(
          { context: { selectionType: "text", selectedContent: "段落内容" } },
          { ip: "198.51.100.7" },
        ),
        BASE_ENV,
        mockFetch,
      );
      expect(okRes.status).toBe(200);
    }

    const blocked = await handleRequest(
      makeAskRequest(
        { context: { selectionType: "text", selectedContent: "段落内容" } },
        { ip: "198.51.100.7" },
      ),
      BASE_ENV,
      mockFetch,
    );
    expect(blocked.status).toBe(429);
    expect(blocked.headers.get("Retry-After")).toBeTruthy();
  });
});
