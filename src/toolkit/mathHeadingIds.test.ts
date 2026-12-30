import { markdownToHtml, mdxToJs } from "satteri";
import { describe, expect, it } from "vitest";

import katex from "../satteri-plugins/katex";
import {
  applyMathHeadingIds,
  collectMathHeadings,
  HeadingSlugger,
} from "../satteri-plugins/math-heading-ids";

describe("math-heading-ids", () => {
  it("Markdown 标题中的 LaTeX 生成干净 slug，不再因 KaTeX DOM 重复三遍", async () => {
    const source = [
      "## 欧拉公式：$v+f=e+2$",
      "",
      "### $\\epsilon$-greedy策略",
      "",
      "## 普通标题",
      "",
      "## 自定义标题 {#custom-id}",
    ].join("\n");

    const { html } = await markdownToHtml(source, {
      features: { math: true, headingAttributes: true },
      mdastPlugins: [collectMathHeadings(), katex()],
      hastPlugins: [applyMathHeadingIds()],
    });

    expect(html).toContain('<h2 id="欧拉公式vfe2">');
    expect(html).not.toContain("欧拉公式vfe2vfe2vfe2");
    expect(html).toContain('<h3 id="epsilon-greedy策略">');
    expect(html).toContain('<h2 id="普通标题">');
    expect(html).toContain('<h2 id="custom-id">');
  });

  it("MDX 标题中的 LaTeX 保留公式内容进入 slug，不再丢弃导致重名退化", async () => {
    const source = [
      "# $2^k$因子设计",
      "",
      "## $2^2$因子设计",
      "",
      "## $2^3$因子设计",
      "",
      "## $\\text{B}^+$-树索引",
      "",
      "## 两区组混杂设计（$p=1$）",
    ].join("\n");

    const { code } = await mdxToJs(source, {
      features: { math: true },
      mdastPlugins: [collectMathHeadings(), katex()],
      hastPlugins: [applyMathHeadingIds()],
    });

    expect(code).toContain('"2k因子设计"');
    expect(code).toContain('"22因子设计"');
    expect(code).toContain('"23因子设计"');
    expect(code).toContain('"b-树索引"');
    expect(code).toContain('"两区组混杂设计p1"');
  });

  it("HeadingSlugger 对重复标题追加递增后缀，空结果回退到 heading", () => {
    const slugger = new HeadingSlugger();
    expect(slugger.slug("重复")).toBe("重复");
    expect(slugger.slug("重复")).toBe("重复-1");
    expect(slugger.slug("重复")).toBe("重复-2");
    expect(slugger.slug("+++")).toBe("heading");
    expect(slugger.slug("+++")).toBe("heading-1");
  });
});
