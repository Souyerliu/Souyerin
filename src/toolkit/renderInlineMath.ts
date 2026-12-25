import katex from "katex";

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderLatexInline(latex: string): string {
  try {
    return katex.renderToString(latex, {
      displayMode: false,
      throwOnError: false,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return `<span class="katex-error">${escapeHtml(message)}</span>`;
  }
}

/**
 * 将纯文本中的 `$...$` 行内 LaTeX 公式渲染为 KaTeX HTML，其余文本做 HTML 转义。
 * 支持用 `\$` 表示字面量美元符号；未闭合的 `$` 或空的 `$$` 按普通字符保留。
 */
export function renderInlineMath(text: string): string {
  if (!text) return "";
  if (!text.includes("$")) return escapeHtml(text);

  let html = "";
  let plainBuffer = "";
  let i = 0;

  const flushPlain = () => {
    if (!plainBuffer) return;
    html += escapeHtml(plainBuffer);
    plainBuffer = "";
  };

  while (i < text.length) {
    if (text[i] === "\\" && text[i + 1] === "$") {
      plainBuffer += "$";
      i += 2;
      continue;
    }

    if (text[i] === "$") {
      // 跳过连续的 $$（不按行内空公式解析）
      if (text[i + 1] === "$") {
        plainBuffer += "$$";
        i += 2;
        continue;
      }

      // 向后寻找下一个未转义的 $
      let closeIndex = -1;
      for (let j = i + 1; j < text.length; j += 1) {
        if (text[j] === "\\" && j + 1 < text.length) {
          j += 1;
          continue;
        }
        if (text[j] === "$") {
          closeIndex = j;
          break;
        }
      }

      if (closeIndex > i + 1) {
        const latex = text.slice(i + 1, closeIndex).trim();
        if (latex) {
          flushPlain();
          html += renderLatexInline(latex);
          i = closeIndex + 1;
          continue;
        }
      }

      plainBuffer += "$";
      i += 1;
      continue;
    }

    plainBuffer += text[i];
    i += 1;
  }

  flushPlain();
  return html;
}
