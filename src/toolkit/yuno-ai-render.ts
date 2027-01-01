import katex from "katex";

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderKatexSafe(latex: string, displayMode: boolean): string {
  try {
    return katex.renderToString(latex.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
    });
  } catch {
    return `<code>${escapeHtml(latex)}</code>`;
  }
}

function renderInlineMarkdown(text: string, tokens: string[]): string {
  const pushToken = (html: string): string => {
    const idx = tokens.push(html) - 1;
    return `@@YUNOTOK${idx}@@`;
  };

  let working = text;

  // 1. 行内代码
  working = working.replace(/`([^`\n]+)`/g, (_m, code: string) =>
    pushToken(`<code>${escapeHtml(code)}</code>`),
  );

  // 2. 行内公式 $...$（忽略转义 \$ 与空公式）
  working = working.replace(/(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$/g, (_m, latex: string) =>
    pushToken(renderKatexSafe(latex, false)),
  );

  // 3. 转义 HTML 后再处理粗体/斜体
  working = escapeHtml(working);
  working = working.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  working = working.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");

  // 4. 还原占位 token
  return working.replace(/@@YUNOTOK(\d+)@@/g, (_m, idx: string) => tokens[Number(idx)] ?? "");
}

/**
 * 轻量且 XSS 安全的 Markdown + KaTeX 渲染器，专为 Yuno AI 浮层流式回复设计。
 */
export function renderYunoMarkdown(markdown: string): string {
  if (!markdown || !markdown.trim()) return "";

  const blockTokens: string[] = [];
  const pushBlock = (html: string): string => {
    const idx = blockTokens.push(html) - 1;
    return `\n@@YUNOBLK${idx}@@\n`;
  };

  let source = markdown.replace(/\r\n?/g, "\n");

  // 提取围栏代码块（支持流式未闭合代码块）
  source = source.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)(?:```|$)/g, (_m, lang: string, code: string) => {
    const langAttr = lang ? ` data-lang="${escapeHtml(lang)}"` : "";
    return pushBlock(`<pre class="yuno-ai-code"${langAttr}><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
  });

  // 提取块级公式 $$...$$
  source = source.replace(/\$\$([\s\S]+?)\$\$/g, (_m, latex: string) => {
    return pushBlock(`<div class="yuno-ai-math-block">${renderKatexSafe(latex, true)}</div>`);
  });

  const lines = source.split("\n");
  const htmlParts: string[] = [];
  let listType: "ul" | "ol" | null = null;
  let paragraphLines: string[] = [];

  const flushParagraph = () => {
    if (paragraphLines.length === 0) return;
    const inlineTokens: string[] = [];
    const content = paragraphLines
      .map((line) => renderInlineMarkdown(line, inlineTokens))
      .join("<br />");
    htmlParts.push(`<p>${content}</p>`);
    paragraphLines = [];
  };

  const flushList = () => {
    if (!listType) return;
    htmlParts.push(`</${listType}>`);
    listType = null;
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();

    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    const blockMatch = /^@@YUNOBLK(\d+)@@$/.exec(trimmed);
    if (blockMatch) {
      flushParagraph();
      flushList();
      htmlParts.push(blockTokens[Number(blockMatch[1])] ?? "");
      continue;
    }

    const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      flushList();
      const level = Math.min(headingMatch[1].length + 2, 6);
      const inlineTokens: string[] = [];
      htmlParts.push(`<h${level}>${renderInlineMarkdown(headingMatch[2], inlineTokens)}</h${level}>`);
      continue;
    }

    const ulMatch = /^[-*+]\s+(.+)$/.exec(trimmed);
    if (ulMatch) {
      flushParagraph();
      if (listType !== "ul") {
        flushList();
        listType = "ul";
        htmlParts.push("<ul>");
      }
      const inlineTokens: string[] = [];
      htmlParts.push(`<li>${renderInlineMarkdown(ulMatch[1], inlineTokens)}</li>`);
      continue;
    }

    const olMatch = /^\d+\.\s+(.+)$/.exec(trimmed);
    if (olMatch) {
      flushParagraph();
      if (listType !== "ol") {
        flushList();
        listType = "ol";
        htmlParts.push("<ol>");
      }
      const inlineTokens: string[] = [];
      htmlParts.push(`<li>${renderInlineMarkdown(olMatch[1], inlineTokens)}</li>`);
      continue;
    }

    flushList();
    paragraphLines.push(trimmed);
  }

  flushParagraph();
  flushList();

  return htmlParts.join("");
}
