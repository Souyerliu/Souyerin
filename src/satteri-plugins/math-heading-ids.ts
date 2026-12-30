import { defineHastPlugin, defineMdastPlugin } from "satteri";
import type { HastPluginDefinition, MdastPluginDefinition } from "satteri";
import type { Element } from "hast";

interface CollectedHeading {
  depth: number;
  text: string;
  hasMath: boolean;
}

interface MathHeadingState {
  headings: CollectedHeading[];
  cursor: number;
  slugger: HeadingSlugger;
}

const stateByData = new WeakMap<Record<string, unknown>, MathHeadingState>();

/**
 * 与 github-slugger 保持一致的标题 slug 生成器：
 * 小写化、剔除标点与符号（保留字母/数字/组合音标/空格/连字符/下划线）、
 * 空格转为连字符，并对同文档内重复 slug 追加 `-1`、`-2` 后缀。
 */
export class HeadingSlugger {
  private occurrences = new Map<string, number>();

  register(existingId: string): void {
    if (!this.occurrences.has(existingId)) {
      this.occurrences.set(existingId, 0);
    }
  }

  slug(value: string): string {
    const base = slugifyHeadingText(value) || "heading";
    let candidate = base;

    while (this.occurrences.has(candidate)) {
      const next = (this.occurrences.get(base) ?? 0) + 1;
      this.occurrences.set(base, next);
      candidate = `${base}-${next}`;
    }

    this.occurrences.set(candidate, 0);
    return candidate;
  }
}

export function slugifyHeadingText(value: string): string {
  if (typeof value !== "string") return "";
  return value
    .toLowerCase()
    .replace(/[^\p{L}\p{M}\p{N} _-]/gu, "")
    .replace(/ /g, "-");
}

const LATEX_TEXT_WRAPPER_REGEX =
  /\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|boldsymbol|operatorname)(?=\s*\{)/g;

function normalizeLatexForSlug(latex: string): string {
  return latex.replace(LATEX_TEXT_WRAPPER_REGEX, "");
}

function collectMdastHeadingInfo(node: unknown): { text: string; hasMath: boolean } {
  let text = "";
  let hasMath = false;

  const walk = (current: unknown): void => {
    if (!current || typeof current !== "object") return;
    const record = current as {
      type?: string;
      value?: unknown;
      alt?: unknown;
      children?: unknown[];
    };

    if (record.type === "inlineMath" || record.type === "math") {
      hasMath = true;
      if (typeof record.value === "string") {
        text += normalizeLatexForSlug(record.value);
      }
      return;
    }

    if (record.type === "text" || record.type === "inlineCode") {
      if (typeof record.value === "string") {
        text += record.value;
      }
      return;
    }

    if (record.type === "image") {
      if (typeof record.alt === "string") {
        text += record.alt;
      }
      return;
    }

    if (Array.isArray(record.children)) {
      for (const child of record.children) {
        walk(child);
      }
    }
  };

  walk(node);
  return { text, hasMath };
}

function getOrCreateState(data: Record<string, unknown>): MathHeadingState {
  let state = stateByData.get(data);
  if (!state) {
    state = {
      headings: [],
      cursor: 0,
      slugger: new HeadingSlugger(),
    };
    stateByData.set(data, state);
  }
  return state;
}

/**
 * mdast 阶段（必须在 satteriKatex 之前运行）：
 * 记录每个标题的层级、是否包含公式，以及包含原始 LaTeX 文本的纯文本内容。
 */
export function collectMathHeadings(): MdastPluginDefinition {
  return defineMdastPlugin({
    name: "collect-math-headings",
    heading(node, ctx) {
      const state = getOrCreateState(ctx.data);
      const { text, hasMath } = collectMdastHeadingInfo(node);
      state.headings.push({
        depth: node.depth,
        text,
        hasMath,
      });
    },
  });
}

/**
 * hast 阶段（在 Astro 内置 heading-ids 之前运行）：
 * 为所有标题生成一致的 id 属性。
 * - 包含 LaTeX 的标题使用 mdast 原始公式文本生成 slug，避免 MDX 丢失公式或 Markdown KaTeX DOM 文本重复三遍。
 * - 普通标题沿用 hast 文本内容，与默认行为一致。
 * - 已有显式 id（如 `{#custom-id}`）的标题保持不变。
 */
export function applyMathHeadingIds(): HastPluginDefinition {
  return defineHastPlugin({
    name: "apply-math-heading-ids",
    element: {
      filter: ["h1", "h2", "h3", "h4", "h5", "h6"],
      visit(node: Element, ctx) {
        const state = getOrCreateState(ctx.data);
        const depth = Number.parseInt(node.tagName[1], 10);
        const candidate = state.headings[state.cursor];
        let matched: CollectedHeading | undefined;

        if (candidate && candidate.depth === depth) {
          matched = candidate;
          state.cursor += 1;
        }

        const existingId = node.properties?.id;
        if (typeof existingId === "string" && existingId.length > 0) {
          state.slugger.register(existingId);
          return;
        }

        const sourceText = matched?.hasMath ? matched.text : ctx.textContent(node);
        const slug = state.slugger.slug(sourceText);
        ctx.setProperty(node, "id", slug);
      },
    },
  });
}
