import { cleanup, fireEvent, render, screen, waitFor } from "@solidjs/testing-library";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import YunoAiAssistant from "./YunoAiAssistant";

function makeSseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

function setupPostDom(): void {
  const host = document.createElement("div");
  host.id = "test-article-host";
  host.innerHTML = `
    <div id="waifu" style="display: block"></div>
    <article class="post block">
      <h1>测试文章标题</h1>
      <div class="body md">
        <div class="post-content">
          <h2>核心概念</h2>
          <p id="sample-para-1">第一段需要由乃解释的正文内容。</p>
          <p id="sample-para-2">第二段补充说明与推导。</p>
          <p id="sample-para-3">第三段用于追问时追加遮罩。</p>
        </div>
      </div>
    </article>
  `;
  document.body.appendChild(host);
}

describe("YunoAiAssistant", () => {
  beforeEach(() => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      writable: true,
      value: 1440,
    });
    window.history.pushState({}, "", "/posts/sample-post/");
    localStorage.setItem("modelId", "2");
    setupPostDom();
  });

  afterEach(() => {
    cleanup();
    document.getElementById("test-article-host")?.remove();
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it("hides trigger when mascot is not Yuno or not on a post page", () => {
    localStorage.setItem("modelId", "1");
    const { unmount } = render(() => <YunoAiAssistant />);
    expect(screen.queryByText("问问 Yuno AI")).toBeNull();
    unmount();

    localStorage.setItem("modelId", "2");
    window.history.pushState({}, "", "/");
    render(() => <YunoAiAssistant />);
    expect(screen.queryByText("问问 Yuno AI")).toBeNull();
  });

  it("supports multi-mask selection, dblclick removal, Enter confirm, and follow-up mask attachment", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        makeSseResponse([
          'data: {"delta":"嗯，这两段是连在一起的。"}\n\n',
          "data: [DONE]\n\n",
        ]),
      )
      .mockResolvedValueOnce(
        makeSseResponse([
          'data: {"delta":"结合第三段看就更清楚了。"}\n\n',
          "data: [DONE]\n\n",
        ]),
      );

    render(() => <YunoAiAssistant endpoint="https://yuno-ai.souyerin.top/api/yuno-ask" />);

    const trigger = await screen.findByText("问问 Yuno AI");
    fireEvent.click(trigger);

    const para1 = document.getElementById("sample-para-1")!;
    const para2 = document.getElementById("sample-para-2")!;
    const para3 = document.getElementById("sample-para-3")!;

    // 连续选中两个遮罩
    fireEvent.click(para1);
    fireEvent.click(para2);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(await screen.findByText("#1 正文")).toBeTruthy();
    const badge2 = await screen.findByText("#2 正文");

    // 双击第二个遮罩取消它，再重新选上
    fireEvent.dblClick(badge2.parentElement!);
    expect(screen.queryByText("#2 正文")).toBeNull();
    fireEvent.click(para2);
    expect(await screen.findByText("#2 正文")).toBeTruthy();

    // 按 Enter 合并发送两个遮罩
    fireEvent.keyDown(window, { key: "Enter" });

    await waitFor(() => {
      expect(screen.getByText("千石由乃 · AI")).toBeTruthy();
      expect(screen.getByText("嗯，这两段是连在一起的。")).toBeTruthy();
    });

    const firstPayload = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body)) as {
      context: { selectedContent: string };
    };
    expect(firstPayload.context.selectedContent).toContain("第一段需要由乃解释的正文内容。");
    expect(firstPayload.context.selectedContent).toContain("第二段补充说明与推导。");

    // 追问时点击 "+ 选区" 追加选择第三段遮罩
    await screen.findByText("发送");
    fireEvent.click(screen.getByText("+ 选区"));
    fireEvent.click(para3);

    const input = screen.getByPlaceholderText("继续追问…") as HTMLTextAreaElement;
    fireEvent.input(input, { target: { value: "和这段有什么联系？" } });
    fireEvent.click(screen.getAllByText("发送").at(-1)!);

    await waitFor(() => {
      expect(screen.getByText("结合第三段看就更清楚了。")).toBeTruthy();
    });

    const secondPayload = JSON.parse(String(fetchMock.mock.calls[1]?.[1]?.body)) as {
      messages: Array<{ role: string; content: string }>;
    };
    const lastUserMsg = secondPayload.messages.at(-1)?.content ?? "";
    expect(lastUserMsg).toContain("和这段有什么联系？");
    expect(lastUserMsg).toContain("第三段用于追问时追加遮罩。");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("creates only one candidate mask when drag-selecting text followed by click", async () => {
    render(() => <YunoAiAssistant endpoint="https://yuno-ai.souyerin.top/api/yuno-ask" />);

    fireEvent.click(await screen.findByText("问问 Yuno AI"));

    const para1 = document.getElementById("sample-para-1")!;
    const textNode = para1.firstChild!;
    let currentTop = 120;
    const range = document.createRange();
    range.setStart(textNode, 0);
    range.setEnd(textNode, 6);
    range.cloneRange = () => range;
    range.getBoundingClientRect = () => new DOMRect(100, currentTop, 80, 20);

    const selection = window.getSelection()!;
    selection.removeAllRanges();
    selection.addRange(range);

    // 模拟浏览器划词事件流：mousedown -> mouseup (位移 > 6px) -> 紧随其后的 click
    fireEvent.mouseDown(para1, { button: 0, clientX: 100, clientY: 120 });
    fireEvent.mouseUp(para1, { button: 0, clientX: 180, clientY: 120 });
    fireEvent.click(para1);

    const badge = await screen.findByText("#1 正文");
    expect(screen.queryByText("#2 正文")).toBeNull();
    expect(screen.getByText("已选 1")).toBeTruthy();

    // 滚动页面后，划词候选遮罩应跟随 Range 的新位置移动
    currentTop = 40;
    fireEvent.scroll(window);
    expect((badge.parentElement as HTMLElement).style.top).toBe("36px");
  });
});
