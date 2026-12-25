import { describe, expect, it } from "vitest";
import { renderInlineMath } from "./renderInlineMath";

describe("renderInlineMath", () => {
  it("将文本中的行内 LaTeX 公式渲染为 KaTeX HTML 并保留前后文字", () => {
    const html = renderInlineMath(
      String.raw`展开查看带截距项时 $(\boldsymbol{X}^\top \boldsymbol{X})^{-1}$ 分块求逆与马氏距离推导`,
    );

    expect(html).toContain("展开查看带截距项时 ");
    expect(html).toContain('class="katex"');
    expect(html).toContain('class="katex-html"');
    expect(html).toContain(" 分块求逆与马氏距离推导");
    expect(html).not.toContain("$");
  });

  it("支持同一段文字中的多个行内公式", () => {
    const html = renderInlineMath(
      String.raw`当 $q=1$ 时，$\boldsymbol{a}^\top\boldsymbol{\beta}$ 的置信区间`,
    );

    const katexMatches = html.match(/class="katex"/g) ?? [];
    expect(katexMatches.length).toBe(2);
    expect(html).toContain("当 ");
    expect(html).toContain(" 的置信区间");
  });

  it("对普通文本做 HTML 转义，防止 XSS", () => {
    const html = renderInlineMath('<script>alert("x")</script> 与 $a < b$');

    expect(html).toContain("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;");
    expect(html).toContain('class="katex"');
  });

  it("支持 \\$ 转义为字面量美元符号，未闭合的 $ 保持原样", () => {
    expect(renderInlineMath(String.raw`价格为 \$100 元`)).toBe("价格为 $100 元");
    expect(renderInlineMath("单个 $ 不应报错")).toBe("单个 $ 不应报错");
  });
});
