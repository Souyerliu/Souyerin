// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import {
  extractContextFromElement,
  extractContextFromRange,
  findArticleContentRoot,
  resolvePickTarget,
} from "./yuno-ai-extract";

function renderDoc(html: string): Document {
  document.body.innerHTML = html;
  return document;
}

describe("yuno-ai-extract", () => {
  it("finds normal and decrypted post content roots, and returns null when locked", () => {
    renderDoc(`
      <article class="post block">
        <div class="body md">
          <div class="encrypted-post"><form>请输入密码</form></div>
        </div>
      </article>
    `);
    expect(findArticleContentRoot(document)).toBeNull();

    renderDoc(`
      <article class="post block">
        <div class="body md">
          <div class="encrypted-content"><p>解密后的正文</p></div>
        </div>
      </article>
    `);
    expect(findArticleContentRoot(document)?.className).toBe("encrypted-content");

    renderDoc(`
      <article class="post block">
        <div class="body md">
          <div class="post-content"><p>普通文章正文</p></div>
        </div>
      </article>
    `);
    expect(findArticleContentRoot(document)?.className).toBe("post-content");
  });

  it("extracts display and inline KaTeX formulas with LaTeX source and context", () => {
    renderDoc(`
      <article class="post block">
        <h1>概率论基础</h1>
        <div class="body md">
          <div class="post-content">
            <h2>贝叶斯定理</h2>
            <p>我们先回顾条件概率的定义。</p>
            <span class="katex-display">
              <span class="katex">
                <span class="katex-mathml">
                  <math><semantics><mrow>P(A|B)</mrow><annotation encoding="application/x-tex">P(A|B) = \\frac{P(B|A)P(A)}{P(B)}</annotation></semantics></math>
                </span>
                <span class="katex-html">P(A|B)=P(B|A)P(A)/P(B)</span>
              </span>
            </span>
            <p>其中 <span class="katex"><span class="katex-mathml"><math><semantics><annotation encoding="application/x-tex">P(B) &gt; 0</annotation></semantics></math></span><span class="katex-html">P(B)>0</span></span> 是先验边缘概率。</p>
          </div>
        </div>
      </article>
    `);

    const root = findArticleContentRoot(document)!;
    const displayHtmlNode = root.querySelector(".katex-display .katex-html")!;
    const pickedDisplay = resolvePickTarget(displayHtmlNode, root);
    expect(pickedDisplay?.selectionType).toBe("formula");

    const displayCtx = extractContextFromElement(pickedDisplay!, root, document)!;
    expect(displayCtx.articleTitle).toBe("概率论基础");
    expect(displayCtx.sectionHeading).toBe("贝叶斯定理");
    expect(displayCtx.selectedContent).toBe("$$P(A|B) = \\frac{P(B|A)P(A)}{P(B)}$$");
    expect(displayCtx.surroundingText).toContain("我们先回顾条件概率的定义");
    expect(displayCtx.surroundingText).toContain("$P(B) > 0$");

    // 选中整段混合文字+公式时，不重复输出 KaTeX HTML/MathML，而是还原为 $...$
    const mixedParagraph = root.querySelectorAll("p")[1]!;
    const pickedPara = resolvePickTarget(mixedParagraph.firstChild, root)!;
    expect(pickedPara.selectionType).toBe("text");
    const paraCtx = extractContextFromElement(pickedPara, root, document)!;
    expect(paraCtx.selectedContent).toBe("其中 $P(B) > 0$ 是先验边缘概率。");
  });

  it("extracts code block text without toolbar button labels", () => {
    renderDoc(`
      <article class="post block">
        <h1>Astro 笔记</h1>
        <div class="body md">
          <div class="post-content">
            <h2>自定义元素</h2>
            <code-block>
              <button>复制代码</button>
              <pre class="astro-code"><code>const answer = 42;\nconsole.log(answer);</code></pre>
            </code-block>
          </div>
        </div>
      </article>
    `);

    const root = findArticleContentRoot(document)!;
    const codeNode = root.querySelector("code")!;
    const picked = resolvePickTarget(codeNode, root)!;
    expect(picked.selectionType).toBe("code");

    const ctx = extractContextFromElement(picked, root, document)!;
    expect(ctx.selectedContent).toBe("const answer = 42;\nconsole.log(answer);");
    expect(ctx.selectedContent).not.toContain("复制代码");
  });

  it("extracts free-selected range spanning text and inline formula", () => {
    renderDoc(`
      <article class="post block">
        <h1>线性代数</h1>
        <div class="body md">
          <div class="post-content">
            <p id="target">特征值满足 <span class="katex"><span class="katex-mathml"><math><semantics><annotation encoding="application/x-tex">Ax = \\lambda x</annotation></semantics></math></span><span class="katex-html">Ax=λx</span></span> 这一关系。</p>
          </div>
        </div>
      </article>
    `);

    const root = findArticleContentRoot(document)!;
    const p = root.querySelector("#target")!;
    const range = document.createRange();
    range.selectNodeContents(p);

    const ctx = extractContextFromRange(range, root, document)!;
    expect(ctx.selectionType).toBe("text");
    expect(ctx.selectedContent).toBe("特征值满足 $Ax = \\lambda x$ 这一关系。");
  });
});
