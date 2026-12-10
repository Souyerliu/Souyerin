/**
 * Satteri 的 Markdown raw HTML 兼容路径可能把 KaTeX 包成嵌套段落：
 *   <p>正文 <p><span class="katex">...</span></p></p>
 *
 * 只移除“整个段落内容仅为单个 KaTeX 根节点”的那一层 `<p>...</p>`，
 * 避免误伤以行内公式开头的正常段落（如 `<p><span class="katex">...</span> 正文</p>`），
 * 且公式内部的 span、MathML 和 SVG 不做任何字符串改写。
 */
const KATEX_PARAGRAPH_START = /<p><span class="katex(?:-display)?">/g;
const SPAN_TAG = /<\/?span(?:\s[^>]*)?>/g;

function findClosingSpanEnd(html: string, spanStart: number): number {
  SPAN_TAG.lastIndex = spanStart;
  let depth = 0;

  while (true) {
    const match = SPAN_TAG.exec(html);
    if (!match) return -1;

    if (match[0].startsWith("</")) {
      depth -= 1;
      if (depth === 0) {
        return SPAN_TAG.lastIndex;
      }
    } else {
      depth += 1;
    }
  }
}

export function normalizeRenderedMath(html: string): string {
  KATEX_PARAGRAPH_START.lastIndex = 0;
  let result = "";
  let cursor = 0;

  while (true) {
    const match = KATEX_PARAGRAPH_START.exec(html);
    if (!match) break;

    const paragraphStart = match.index;
    const spanStart = paragraphStart + 3;
    const spanEnd = findClosingSpanEnd(html, spanStart);
    if (spanEnd === -1 || !html.startsWith("</p>", spanEnd)) {
      continue;
    }

    result += html.slice(cursor, paragraphStart);
    result += html.slice(spanStart, spanEnd);
    cursor = spanEnd + 4;
    KATEX_PARAGRAPH_START.lastIndex = cursor;
  }

  if (cursor === 0) return html;
  return result + html.slice(cursor);
}
