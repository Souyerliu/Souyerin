import { describe, expect, it } from "vitest";

import { normalizeRenderedMath } from "./normalizeRenderedMath";

const INLINE_KATEX =
  '<span class="katex"><span class="katex-mathml"><math><mi>x</mi></math></span><span class="katex-html"><span class="base"><span class="mord">x</span></span></span></span>';
const DISPLAY_KATEX = `<span class="katex-display">${INLINE_KATEX}</span>`;

describe("normalizeRenderedMath", () => {
  it("保留以行内公式开头的正常段落，不附加多余的 $ 符号", () => {
    const html = `<div class="mdx-collapse__content"><p>${INLINE_KATEX} 最优解为 ${INLINE_KATEX}，最优值 1。</p><p>${INLINE_KATEX} 唯一解为 ${INLINE_KATEX}。</p></div>`;
    const normalized = normalizeRenderedMath(html);

    expect(normalized).toBe(html);
    expect(normalized).not.toContain("$");
  });

  it("移除 Satteri rawHtml 产生的嵌套行内公式段落", () => {
    const html = `<p>正文 <p>${INLINE_KATEX}</p> 后面</p>`;
    expect(normalizeRenderedMath(html)).toBe(`<p>正文 ${INLINE_KATEX} 后面</p>`);
  });

  it("保留独立行内公式的外层段落", () => {
    const html = `<p><p>${INLINE_KATEX}</p></p>`;
    expect(normalizeRenderedMath(html)).toBe(`<p>${INLINE_KATEX}</p>`);
  });

  it("移除包裹单个行间公式的段落且不残留 $", () => {
    const html = `<p>${DISPLAY_KATEX}</p>`;
    const normalized = normalizeRenderedMath(html);

    expect(normalized).toBe(DISPLAY_KATEX);
    expect(normalized).not.toContain("$");
  });

  it("移除表格单元格内单个行内公式的多余段落", () => {
    const html = `<td><p>${INLINE_KATEX}</p></td>`;
    expect(normalizeRenderedMath(html)).toBe(`<td>${INLINE_KATEX}</td>`);
  });

  it("行内公式开头段落内部存在嵌套公式段落时只移除内层段落", () => {
    const html = `<p>${INLINE_KATEX} 正文 <p>${INLINE_KATEX}</p> 结尾</p>`;
    expect(normalizeRenderedMath(html)).toBe(`<p>${INLINE_KATEX} 正文 ${INLINE_KATEX} 结尾</p>`);
  });
});
