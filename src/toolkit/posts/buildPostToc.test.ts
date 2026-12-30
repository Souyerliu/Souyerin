import { describe, expect, it } from "vitest";
import katex from "katex";

import { buildPostToc } from "./buildPostToc";

describe("buildPostToc", () => {
  it("为含 KaTeX 公式的标题提取渲染 HTML 与可读纯文本，普通标题不附带多余 html 字段", () => {
    const formulaHtml = katex.renderToString("2^k", { displayMode: false });
    const renderedHtml = [
      `<h1 id="因子设计导论">因子设计导论</h1>`,
      `<h1 id="2k因子设计">${formulaHtml}因子设计</h1>`,
    ].join("\n");

    const toc = buildPostToc(
      [
        { depth: 1, slug: "因子设计导论", text: "因子设计导论" },
        { depth: 1, slug: "2k因子设计", text: "因子设计" },
      ],
      renderedHtml,
    );

    expect(toc).toHaveLength(2);
    expect(toc[0]).toEqual({
      id: "因子设计导论",
      text: "因子设计导论",
      level: 1,
    });
    expect(toc[0].html).toBeUndefined();

    expect(toc[1].id).toBe("2k因子设计");
    expect(toc[1].level).toBe(1);
    expect(toc[1].html).toContain('class="katex"');
    expect(toc[1].html).toContain("因子设计");
    expect(toc[1].text).toBe("2k因子设计");
  });

  it("移除标题内部嵌套的 <a> 标签，避免目录项中出现非法嵌套链接", () => {
    const formulaHtml = katex.renderToString("v+f=e+2", { displayMode: false });
    const renderedHtml = `<h2 id="欧拉公式vfe2"><a href="#欧拉公式vfe2" class="heading-anchor">欧拉公式：${formulaHtml}</a></h2>`;

    const toc = buildPostToc(
      [{ depth: 2, slug: "欧拉公式vfe2", text: "欧拉公式：v+f=e+2v+f=e+2v+f=e+2" }],
      renderedHtml,
    );

    expect(toc[0].html).toBeDefined();
    expect(toc[0].html).not.toContain("<a ");
    expect(toc[0].html).not.toContain("</a>");
    expect(toc[0].html).toContain('class="katex"');
    expect(toc[0].text).toBe("欧拉公式：v+f=e+2");
  });
});
