import { describe, expect, it } from "vitest";
import { renderYunoMarkdown } from "./yuno-ai-render";

describe("yuno-ai-render", () => {
  it("escapes raw HTML to prevent XSS", () => {
    const html = renderYunoMarkdown('嗯，<script>alert(1)</script><img src=x onerror="alert(2)"> 这样安全。');
    expect(html).not.toContain("<script>");
    expect(html).not.toContain("<img");
    expect(html).toContain("&lt;script&gt;alert(1)&lt;/script&gt;");
  });

  it("renders inline and block KaTeX formulas", () => {
    const html = renderYunoMarkdown("行内公式 $E = mc^2$ 和块级公式：\n\n$$\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$$");
    expect(html).toContain("katex");
    expect(html).toContain("yuno-ai-math-block");
    expect(html).toContain("katex-display");
  });

  it("renders markdown lists, bold text, inline code, and streaming code fences", () => {
    const md = [
      "### 重点拆解",
      "- **第一点**：使用 `const` 声明",
      "- *第二点*：保持清晰",
      "",
      "```ts",
      "const x = 1;",
    ].join("\n");

    const html = renderYunoMarkdown(md);
    expect(html).toContain("<h5>重点拆解</h5>");
    expect(html).toContain("<ul><li><strong>第一点</strong>：使用 <code>const</code> 声明</li>");
    expect(html).toContain("<li><em>第二点</em>：保持清晰</li></ul>");
    expect(html).toContain('<pre class="yuno-ai-code" data-lang="ts"><code>const x = 1;</code></pre>');
  });
});
