import { describe, expect, it } from "vitest";
import { YunoApiError, askYunoStream } from "./yuno-ai-client";

function streamFromStrings(parts: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const part of parts) {
        controller.enqueue(encoder.encode(part));
      }
      controller.close();
    },
  });
}

describe("yuno-ai-client", () => {
  it("parses chunked SSE deltas and returns concatenated text", async () => {
    const chunks: string[] = [];
    const mockFetch: typeof fetch = async () =>
      new Response(
        streamFromStrings([
          'data: {"delta":"嗯，',
          '我来看看。"}\n\ndata: {"delta":"这一步很简单。"}\n\ndata: [DONE]\n\n',
        ]),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );

    const full = await askYunoStream({
      endpoint: "https://yuno-ai.souyerin.top/api/yuno-ask",
      context: {
        articleTitle: "测试文章",
        sectionHeading: "第一节",
        selectionType: "text",
        selectedContent: "一段文字",
        surroundingText: "",
      },
      onDelta: (delta) => chunks.push(delta),
      fetchImpl: mockFetch,
    });

    expect(chunks).toEqual(["嗯，我来看看。", "这一步很简单。"]);
    expect(full).toBe("嗯，我来看看。这一步很简单。");
  });

  it("throws YunoApiError with server message on non-OK status", async () => {
    await expect(
      askYunoStream({
        endpoint: "https://yuno-ai.souyerin.top/api/yuno-ask",
        context: {
          articleTitle: "",
          sectionHeading: "",
          selectionType: "text",
          selectedContent: "测试",
          surroundingText: "",
        },
        onDelta: () => {},
        fetchImpl: async () =>
          new Response(JSON.stringify({ error: "提问太快了……先喘口气。" }), {
            status: 429,
            headers: { "Content-Type": "application/json" },
          }),
      }),
    ).rejects.toMatchObject({
      name: "YunoApiError",
      status: 429,
      message: "提问太快了……先喘口气。",
    } satisfies Partial<YunoApiError>);
  });

  it("throws YunoApiError when SSE stream emits an error event", async () => {
    const mockFetch: typeof fetch = async () =>
      new Response(
        streamFromStrings(['data: {"error":"连接中断了"}\n\ndata: [DONE]\n\n']),
        { status: 200, headers: { "Content-Type": "text/event-stream" } },
      );

    await expect(
      askYunoStream({
        endpoint: "https://yuno-ai.souyerin.top/api/yuno-ask",
        context: {
          articleTitle: "",
          sectionHeading: "",
          selectionType: "text",
          selectedContent: "测试",
          surroundingText: "",
        },
        onDelta: () => {},
        fetchImpl: mockFetch,
      }),
    ).rejects.toThrow("连接中断了");
  });
});
