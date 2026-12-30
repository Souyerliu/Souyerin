import type { TocItem } from "@/components/sidebar/SidebarTypes";

export interface HeadingLike {
  depth: number;
  slug: string;
  text: string;
}

const HEADING_TAG_REGEX = /<h([1-6])\b([^>]*)>([\s\S]*?)<\/h\1>/gi;
const ID_ATTR_REGEX = /\bid=(?:"([^"]+)"|'([^']+)')/i;
const ANCHOR_TAG_REGEX = /<\/?a(?:\s[^>]*)?>/gi;
const KATEX_MATHML_REGEX = /<span\s+class="katex-mathml"[^>]*>[\s\S]*?<\/span>/gi;
const HTML_TAG_REGEX = /<[^>]+>/g;

function decodeHtmlEntities(input: string): string {
  return input
    .replaceAll("&amp;", "&")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replaceAll("&#x27;", "'")
    .replaceAll("&nbsp;", " ");
}

function extractHeadingId(attrs: string): string | undefined {
  const match = ID_ATTR_REGEX.exec(attrs);
  if (!match) return undefined;
  return decodeHtmlEntities(match[1] ?? match[2] ?? "");
}

function sanitizeTocInnerHtml(innerHtml: string): string {
  // TOC 外层本身是 <a>，移除标题内部可能存在的嵌套 <a> 标签，仅保留其内容
  return innerHtml.replace(ANCHOR_TAG_REGEX, "").trim();
}

function extractReadableTextFromHeadingHtml(innerHtml: string): string {
  // 移除 katex-mathml（避免 MathML 与 katex-html 文本重复）和所有 HTML 标签
  const withoutMathml = innerHtml.replace(KATEX_MATHML_REGEX, "");
  const stripped = withoutMathml.replace(HTML_TAG_REGEX, "");
  return decodeHtmlEntities(stripped).replace(/\s+/g, " ").trim();
}

function indexRenderedHeadings(renderedHtml: string): Map<string, string> {
  const map = new Map<string, string>();
  HEADING_TAG_REGEX.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = HEADING_TAG_REGEX.exec(renderedHtml)) !== null) {
    const id = extractHeadingId(match[2]);
    if (!id || map.has(id)) continue;
    map.set(id, match[3]);
  }

  return map;
}

/**
 * 基于 Astro headings 元数据与已渲染的正文 HTML 构建文章 TOC。
 * 当标题包含 KaTeX 渲染结果时，保留渲染后的行内 HTML 供左侧目录展示，
 * 同时提供可读的纯文本 fallback（用于无障碍标签与降级显示）。
 */
export function buildPostToc(headings: readonly HeadingLike[], renderedHtml: string): TocItem[] {
  const headingHtmlById = indexRenderedHeadings(renderedHtml);

  return headings.map((heading) => {
    const rawInnerHtml = headingHtmlById.get(heading.slug);
    const hasKatex = rawInnerHtml ? rawInnerHtml.includes("katex") : false;

    if (!rawInnerHtml || !hasKatex) {
      return {
        id: heading.slug,
        text: heading.text,
        level: heading.depth,
      };
    }

    const sanitizedHtml = sanitizeTocInnerHtml(rawInnerHtml);
    const readableText = extractReadableTextFromHeadingHtml(sanitizedHtml) || heading.text;

    return {
      id: heading.slug,
      text: readableText,
      html: sanitizedHtml,
      level: heading.depth,
    };
  });
}
