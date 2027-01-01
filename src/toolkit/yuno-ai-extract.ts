export type YunoSelectionType = "formula" | "text" | "code";

export interface YunoSelectionContext {
  articleTitle: string;
  sectionHeading: string;
  selectionType: YunoSelectionType;
  selectedContent: string;
  surroundingText: string;
}

export interface PickedTarget {
  element: Element;
  selectionType: YunoSelectionType;
}

const CONTENT_ROOT_SELECTOR = "article.post .post-content, article.post .encrypted-content";
const FORMULA_SELECTOR = ".katex-display, .katex";
const CODE_SELECTOR = "code-block, pre.astro-code, pre";
const TEXT_BLOCK_SELECTOR = "p, li, blockquote, h1, h2, h3, h4, h5, h6, td, th, figcaption";

const MAX_SELECTED_CHARS = 2000;
const MAX_SURROUNDING_CHARS = 1000;
const MAX_TITLE_CHARS = 200;

/**
 * 查找当前文章页已渲染的正文根节点（未解锁的加密文章返回 null）。
 */
export function findArticleContentRoot(doc: Document = document): Element | null {
  return doc.querySelector(CONTENT_ROOT_SELECTOR);
}

/**
 * 从任意被悬停/点击的 DOM 节点向上吸附到最合适的语义拾取目标。
 * 优先级：KaTeX 公式 > 代码块 > 文本语义块。
 */
export function resolvePickTarget(node: Node | null, root: Element): PickedTarget | null {
  if (!node) return null;
  const startEl = node.nodeType === 1 ? (node as Element) : node.parentElement;
  if (!startEl || !root.contains(startEl)) return null;

  const displayFormula = startEl.closest(".katex-display");
  if (displayFormula && root.contains(displayFormula)) {
    return { element: displayFormula, selectionType: "formula" };
  }

  const inlineFormula = startEl.closest(".katex");
  if (inlineFormula && root.contains(inlineFormula)) {
    return { element: inlineFormula, selectionType: "formula" };
  }

  const codeEl = startEl.closest(CODE_SELECTOR);
  if (codeEl && root.contains(codeEl)) {
    return { element: codeEl, selectionType: "code" };
  }

  const textBlock = startEl.closest(TEXT_BLOCK_SELECTOR);
  if (textBlock && root.contains(textBlock) && textBlock !== root) {
    return { element: textBlock, selectionType: "text" };
  }

  return null;
}

/**
 * 从 KaTeX 节点读取原始 LaTeX 源码。
 */
export function extractKatexLatex(element: Element): string {
  const annotation = element.querySelector('annotation[encoding="application/x-tex"]');
  const latex = annotation?.textContent?.trim();
  if (latex) return latex;
  return (element.textContent ?? "").trim();
}

/**
 * 将包含普通文本与嵌套 KaTeX 公式的 DOM 子树序列化为清晰文本（公式还原为 $...$ / $$...$$）。
 */
export function serializeNodeWithMath(node: Node): string {
  if (node.nodeType === 3) {
    return node.textContent ?? "";
  }
  if (node.nodeType !== 1 && node.nodeType !== 11) {
    return "";
  }

  if (node.nodeType === 1) {
    const el = node as Element;
    const tag = el.tagName.toLowerCase();
    if (tag === "script" || tag === "style" || tag === "button" || tag === "svg") {
      return "";
    }
    if (el.classList.contains("katex-display")) {
      const latex = extractKatexLatex(el);
      return latex ? ` $$${latex}$$ ` : "";
    }
    if (el.classList.contains("katex")) {
      const latex = extractKatexLatex(el);
      return latex ? ` $${latex}$ ` : "";
    }
    if (tag === "code-block") {
      const pre = el.querySelector("pre code") ?? el.querySelector("pre");
      return pre?.textContent ?? "";
    }
    if (tag === "br") {
      return "\n";
    }
  }

  let output = "";
  for (const child of Array.from(node.childNodes)) {
    output += serializeNodeWithMath(child);
  }
  return output;
}

function normalizeText(raw: string, maxLength: number): string {
  return raw
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/[ \t]{2,}/g, " ")
    .trim()
    .slice(0, maxLength);
}

function extractArticleTitle(doc: Document): string {
  const heading = doc.querySelector("article.post h1, .post-header h1, header h1");
  const fromHeading = heading?.textContent?.trim();
  if (fromHeading) return fromHeading.slice(0, MAX_TITLE_CHARS);
  return (doc.title || "").split("|")[0]?.trim().slice(0, MAX_TITLE_CHARS) || "";
}

function findNearestSectionHeading(target: Element, root: Element): string {
  const headings = Array.from(root.querySelectorAll("h1, h2, h3, h4"));
  let nearest = "";
  for (const heading of headings) {
    const pos = heading.compareDocumentPosition(target);
    // DOCUMENT_POSITION_FOLLOWING (4) 表示 target 在 heading 之后
    if ((pos & 4) !== 0 || heading === target) {
      nearest = normalizeText(serializeNodeWithMath(heading), MAX_TITLE_CHARS);
    } else {
      break;
    }
  }
  return nearest;
}

function findTopLevelBlock(target: Element, root: Element): Element | null {
  let current: Element | null = target;
  while (current && current.parentElement && current.parentElement !== root) {
    current = current.parentElement;
  }
  return current && current.parentElement === root ? current : null;
}

function extractSurroundingText(target: Element, root: Element): string {
  const anchor = findTopLevelBlock(target, root) ?? target;
  const parts: string[] = [];

  const prev = anchor.previousElementSibling;
  if (prev) {
    const prevText = normalizeText(serializeNodeWithMath(prev), 450);
    if (prevText) parts.push(`【上文】${prevText}`);
  }

  // 若选中的是块内行内公式，附带其所在完整段落，方便理解符号含义
  if (target.matches(FORMULA_SELECTOR) && !target.classList.contains("katex-display")) {
    const parentBlock = target.closest(TEXT_BLOCK_SELECTOR);
    if (parentBlock && root.contains(parentBlock) && parentBlock !== target) {
      const parentText = normalizeText(serializeNodeWithMath(parentBlock), 450);
      if (parentText) parts.push(`【所在段落】${parentText}`);
    }
  }

  const next = anchor.nextElementSibling;
  if (next) {
    const nextText = normalizeText(serializeNodeWithMath(next), 450);
    if (nextText) parts.push(`【下文】${nextText}`);
  }

  return parts.join("\n").slice(0, MAX_SURROUNDING_CHARS);
}

/**
 * 从拾取到的语义元素提取完整上下文（文字 / 公式 / 代码块）。
 */
export function extractContextFromElement(
  picked: PickedTarget,
  root: Element,
  doc: Document = document,
): YunoSelectionContext | null {
  let selectedContent = "";

  if (picked.selectionType === "formula") {
    const latex = extractKatexLatex(picked.element);
    if (!latex) return null;
    const isDisplay = picked.element.classList.contains("katex-display");
    selectedContent = isDisplay ? `$$${latex}$$` : `$${latex}$`;
  } else if (picked.selectionType === "code") {
    const codeTarget =
      picked.element.querySelector("pre code") ??
      picked.element.querySelector("pre") ??
      picked.element;
    selectedContent = (codeTarget.textContent ?? "").trim().slice(0, MAX_SELECTED_CHARS);
  } else {
    selectedContent = normalizeText(
      serializeNodeWithMath(picked.element),
      MAX_SELECTED_CHARS,
    );
  }

  if (!selectedContent) return null;

  return {
    articleTitle: extractArticleTitle(doc),
    sectionHeading: findNearestSectionHeading(picked.element, root),
    selectionType: picked.selectionType,
    selectedContent,
    surroundingText: extractSurroundingText(picked.element, root),
  };
}

/**
 * 从用户拖选的 Range / Selection 提取内容（支持选区中夹杂 KaTeX 公式）。
 */
export function extractContextFromRange(
  range: Range,
  root: Element,
  doc: Document = document,
): YunoSelectionContext | null {
  if (range.collapsed) return null;

  const common = range.commonAncestorContainer;
  const anchorEl = common.nodeType === 1 ? (common as Element) : common.parentElement;
  if (!anchorEl || !root.contains(anchorEl)) return null;

  // 如果整个选区落在一个 KaTeX 公式内部，直接按完整公式提取
  const containingFormula = anchorEl.closest(FORMULA_SELECTOR);
  if (containingFormula && root.contains(containingFormula)) {
    return extractContextFromElement(
      { element: containingFormula, selectionType: "formula" },
      root,
      doc,
    );
  }

  const fragment = range.cloneContents();
  const serialized = normalizeText(serializeNodeWithMath(fragment), MAX_SELECTED_CHARS);
  if (!serialized) return null;

  const insideCode = Boolean(anchorEl.closest(CODE_SELECTOR));
  return {
    articleTitle: extractArticleTitle(doc),
    sectionHeading: findNearestSectionHeading(anchorEl, root),
    selectionType: insideCode ? "code" : "text",
    selectedContent: serialized,
    surroundingText: extractSurroundingText(anchorEl, root),
  };
}
