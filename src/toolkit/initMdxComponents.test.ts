// @vitest-environment jsdom

import { beforeEach, describe, expect, it } from "vitest";

import { initMdxComponents } from "./initMdxComponents";

describe("initMdxComponents quiz short-answer mode", () => {
  beforeEach(() => {
    document.body.innerHTML = "";
  });

  it("labels short quiz items as 简答题 and keeps multiple native collapse blocks intact", () => {
    document.body.innerHTML = `
      <div class="md">
        <div class="quiz-group">
          <div class="quiz-item short" data-quiz-type="short" data-answer-color="orange">
            <div class="quiz-question">
              <p>证明以下两个结论：</p>
            </div>
            （1）第一小问
            <details class="mdx-collapse">
              <summary class="mdx-collapse__summary">点击查看第1问答案</summary>
              <div class="mdx-collapse__content"><p>答案一</p></div>
            </details>
            （2）第二小问
            <details class="mdx-collapse green">
              <summary class="mdx-collapse__summary">点击查看第2问答案</summary>
              <div class="mdx-collapse__content"><p>答案二</p></div>
            </details>
          </div>
        </div>
      </div>
    `;

    initMdxComponents();

    const item = document.querySelector<HTMLElement>(".quiz-item.short");
    const firstP = item?.querySelector<HTMLParagraphElement>(".quiz-question > p:first-child");
    const details = item?.querySelectorAll("details.mdx-collapse");

    expect(firstP?.dataset.type).toBe("简答题");
    expect(item?.dataset.quizBound).toBe("true");
    expect(item?.querySelector(".quiz-check-btn")).toBeNull();
    expect(details).toHaveLength(2);
    expect(details?.[0].querySelector("summary")?.textContent).toBe("点击查看第1问答案");
    expect(details?.[1].classList.contains("green")).toBe(true);
  });

  it("converts one or more .quiz-answer blocks inside short quiz items into collapsible answers", () => {
    document.body.innerHTML = `
      <div class="md">
        <div class="quiz-group" data-answer-color="blue">
          <div class="quiz-item short" data-quiz-type="short">
            <div class="quiz-question">
              <p>多折叠答案测试</p>
              <div class="quiz-answer">默认标题答案</div>
              <div
                class="quiz-answer"
                data-title="点击查看补充证明"
                data-color="aqua"
                data-open="true"
                style="--note-border: var(--color-red);"
              >
                <span class="katex">x^2</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    initMdxComponents();

    const item = document.querySelector<HTMLElement>(".quiz-item.short");
    const collapses = item?.querySelectorAll<HTMLDetailsElement>(
      "details.mdx-collapse.quiz-short-answer",
    );

    expect(item?.querySelector(".quiz-answer")).toBeNull();
    expect(collapses).toHaveLength(2);

    expect(collapses?.[0].querySelector(".mdx-collapse__summary")?.textContent).toBe(
      "点击查看答案",
    );
    expect(collapses?.[0].querySelector(".mdx-collapse__content")?.textContent).toContain(
      "默认标题答案",
    );
    expect(collapses?.[0].open).toBe(false);

    expect(collapses?.[1].querySelector(".mdx-collapse__summary")?.textContent).toBe(
      "点击查看补充证明",
    );
    expect(collapses?.[1].dataset.color).toBe("aqua");
    expect(collapses?.[1].getAttribute("style")).toContain("--note-border: var(--color-red);");
    expect(collapses?.[1].open).toBe(true);
    expect(collapses?.[1].querySelector(".mdx-collapse__content .katex")?.textContent).toBe("x^2");
  });

  it("preserves existing quiz type labels and interactions", () => {
    document.body.innerHTML = `
      <div class="md">
        <div class="quiz-group">
          <div class="quiz-item single" data-quiz-type="single">
            <div class="quiz-question">
              <p>单选题干</p>
              <ul class="quiz-options">
                <li class="quiz-option" data-correct="true">A</li>
                <li class="quiz-option">B</li>
              </ul>
              <div class="quiz-answer">解析</div>
            </div>
          </div>
          <div class="quiz-item multi" data-quiz-type="multi">
            <div class="quiz-question"><p>多选题干</p></div>
          </div>
          <div class="quiz-item true" data-quiz-type="true">
            <div class="quiz-question"><p>判断题干</p></div>
          </div>
          <div class="quiz-item fill" data-quiz-type="fill">
            <div class="quiz-question"><p>填空题干</p></div>
          </div>
        </div>
      </div>
    `;

    initMdxComponents();

    expect(document.querySelector<HTMLElement>(".quiz-item.single p")?.dataset.type).toBe("单选题");
    expect(document.querySelector<HTMLElement>(".quiz-item.multi p")?.dataset.type).toBe("多选题");
    expect(document.querySelector<HTMLElement>(".quiz-item.true p")?.dataset.type).toBe("判断题");
    expect(document.querySelector<HTMLElement>(".quiz-item.fill p")?.dataset.type).toBe("填空题");
  });
});
