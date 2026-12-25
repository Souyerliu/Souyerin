/**
 * Pagefind 搜索结果二次重排与高亮工具。
 *
 * 目标：在保留 Pagefind 静态分片索引的基础上，优先将「完全匹配」结果排在
 * 「部分匹配」之前，并为精确命中生成安全的高亮片段（不依赖 innerHTML）。
 */

export interface PagefindSubResult {
  title: string;
  url: string;
  excerpt: string;
}

export interface PagefindResultData {
  url: string;
  content: string;
  word_count?: number;
  excerpt: string;
  meta?: {
    title?: string;
    image?: string;
    [key: string]: string | undefined;
  };
  sub_results?: PagefindSubResult[];
}

export interface PagefindSearchResult {
  id: string;
  score: number;
  data: () => Promise<PagefindResultData>;
}

export interface PagefindSearchResponse {
  results: PagefindSearchResult[];
}

export interface PagefindModule {
  init?: () => Promise<void>;
  options?: (opts: Record<string, unknown>) => Promise<void>;
  search: (query: string) => Promise<PagefindSearchResponse>;
}

export interface HighlightSegment {
  text: string;
  highlighted: boolean;
}

export type MatchLevel =
  | "exact-title"
  | "title"
  | "exact-heading"
  | "exact-content"
  | "all-terms"
  | "partial";

export interface RankedSubResult {
  title: string;
  url: string;
  titleSegments: HighlightSegment[];
  excerptSegments: HighlightSegment[];
  isExactMatch: boolean;
}

export interface RankedSearchItem {
  id: string;
  url: string;
  title: string;
  titleSegments: HighlightSegment[];
  excerptSegments: HighlightSegment[];
  subResults: RankedSubResult[];
  matchTier: number;
  matchLevel: MatchLevel;
  pagefindScore: number;
}

export interface LoadedPagefindCandidate {
  id: string;
  score: number;
  data: PagefindResultData;
}

/** 参与二次重排的最大候选数量（避免单次请求拉取过多分片，同时覆盖被 BM25 排到后面的精确命中） */
export const MAX_RERANK_CANDIDATES = 40;

/** 供 pagefind.options() 使用的推荐排序参数：强化词项相似度、降低长文长度惩罚 */
export const RECOMMENDED_PAGEFIND_RANKING = {
  termSimilarity: 1.0,
  pageLength: 0.35,
  termFrequency: 0.65,
  termSaturation: 1.4,
} as const;

const EXCERPT_BEFORE_CHARS = 48;
const EXCERPT_AFTER_CHARS = 112;
const FALLBACK_EXCERPT_CHARS = 160;
const MAX_SUB_RESULTS = 3;

export function normalizeSearchText(text: string): string {
  return text.trim().replaceAll(/\s+/g, " ").toLowerCase();
}

export function splitQueryTerms(query: string): string[] {
  const normalized = normalizeSearchText(query);
  if (!normalized) return [];
  return normalized.split(" ").filter(Boolean);
}

function escapeRegExp(value: string): string {
  return value.replaceAll(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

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

/**
 * 将 Pagefind 返回的 excerpt HTML（含 <mark>）安全解析为高亮片段数组。
 */
export function parsePagefindExcerpt(excerptHtml: string): HighlightSegment[] {
  if (!excerptHtml) return [];

  const segments: HighlightSegment[] = [];
  const markPattern = /<mark\b[^>]*>([\s\S]*?)<\/mark>/gi;
  let lastIndex = 0;

  for (const match of excerptHtml.matchAll(markPattern)) {
    const matchIndex = match.index ?? 0;
    if (matchIndex > lastIndex) {
      const plain = decodeHtmlEntities(
        excerptHtml.slice(lastIndex, matchIndex).replaceAll(/<[^>]+>/g, ""),
      );
      if (plain) {
        segments.push({ text: plain, highlighted: false });
      }
    }

    const marked = decodeHtmlEntities((match[1] ?? "").replaceAll(/<[^>]+>/g, ""));
    if (marked) {
      segments.push({ text: marked, highlighted: true });
    }

    lastIndex = matchIndex + match[0].length;
  }

  if (lastIndex < excerptHtml.length) {
    const tail = decodeHtmlEntities(excerptHtml.slice(lastIndex).replaceAll(/<[^>]+>/g, ""));
    if (tail) {
      segments.push({ text: tail, highlighted: false });
    }
  }

  return segments;
}

/**
 * 按完整查询词（优先）或拆分词项对纯文本进行大小写不敏感高亮。
 */
export function highlightTextByQuery(text: string, query: string): HighlightSegment[] {
  if (!text) return [];

  const normalizedQuery = normalizeSearchText(query);
  if (!normalizedQuery) {
    return [{ text, highlighted: false }];
  }

  const lowerText = text.toLowerCase();
  const terms = splitQueryTerms(query);
  const targets = lowerText.includes(normalizedQuery)
    ? [normalizedQuery]
    : [...new Set(terms)].toSorted((a, b) => b.length - a.length);

  if (targets.length === 0) {
    return [{ text, highlighted: false }];
  }

  const pattern = new RegExp(`(${targets.map(escapeRegExp).join("|")})`, "gi");
  const segments: HighlightSegment[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(pattern)) {
    const matchIndex = match.index ?? 0;
    if (matchIndex > lastIndex) {
      segments.push({ text: text.slice(lastIndex, matchIndex), highlighted: false });
    }
    if (match[0]) {
      segments.push({ text: match[0], highlighted: true });
    }
    lastIndex = matchIndex + match[0].length;
  }

  if (lastIndex < text.length) {
    segments.push({ text: text.slice(lastIndex), highlighted: false });
  }

  return segments.length > 0 ? segments : [{ text, highlighted: false }];
}

/**
 * 为搜索结果生成摘要高亮片段：
 * - 若正文完整包含查询词，优先围绕精确命中位置截取上下文并高亮完整查询词；
 * - 否则回退到 Pagefind 自带 excerpt。
 */
export function buildExcerptSegments(
  content: string,
  query: string,
  fallbackExcerptHtml: string,
): HighlightSegment[] {
  const cleanContent = content.replaceAll(/\s+/g, " ").trim();
  const normalizedQuery = normalizeSearchText(query);

  if (cleanContent && normalizedQuery) {
    const matchIndex = cleanContent.toLowerCase().indexOf(normalizedQuery);
    if (matchIndex !== -1) {
      const start = Math.max(0, matchIndex - EXCERPT_BEFORE_CHARS);
      const end = Math.min(
        cleanContent.length,
        matchIndex + normalizedQuery.length + EXCERPT_AFTER_CHARS,
      );
      const prefix = start > 0 ? "…" : "";
      const suffix = end < cleanContent.length ? "…" : "";
      const snippet = `${prefix}${cleanContent.slice(start, end).trim()}${suffix}`;
      return highlightTextByQuery(snippet, normalizedQuery);
    }
  }

  const fallbackSegments = parsePagefindExcerpt(fallbackExcerptHtml);
  if (fallbackSegments.length > 0) {
    return fallbackSegments;
  }

  if (!cleanContent) return [];
  const truncated =
    cleanContent.length > FALLBACK_EXCERPT_CHARS
      ? `${cleanContent.slice(0, FALLBACK_EXCERPT_CHARS).trim()}…`
      : cleanContent;
  return highlightTextByQuery(truncated, query);
}

function buildRankedSubResults(
  subResults: PagefindSubResult[] | undefined,
  pageUrl: string,
  pageTitle: string,
  query: string,
): { items: RankedSubResult[]; hasExactHeadingMatch: boolean } {
  if (!subResults || subResults.length === 0) {
    return { items: [], hasExactHeadingMatch: false };
  }

  const normalizedQuery = normalizeSearchText(query);
  const normalizedPageTitle = normalizeSearchText(pageTitle);

  const filtered = subResults.filter((sub) => {
    const sameUrl = sub.url === pageUrl;
    const sameTitle = normalizeSearchText(sub.title) === normalizedPageTitle;
    return !(sameUrl && sameTitle);
  });

  let hasExactHeadingMatch = false;

  const ranked = filtered.map((sub, index) => {
    const normalizedSubTitle = normalizeSearchText(sub.title);
    const titleExact = Boolean(normalizedQuery) && normalizedSubTitle.includes(normalizedQuery);
    const plainExcerpt = decodeHtmlEntities(sub.excerpt.replaceAll(/<[^>]+>/g, ""));
    const excerptExact =
      Boolean(normalizedQuery) && normalizeSearchText(plainExcerpt).includes(normalizedQuery);

    if (titleExact) {
      hasExactHeadingMatch = true;
    }

    const subTier = titleExact ? 2 : excerptExact ? 1 : 0;

    return {
      subTier,
      index,
      item: {
        title: sub.title,
        url: sub.url,
        titleSegments: highlightTextByQuery(sub.title, query),
        excerptSegments: excerptExact
          ? highlightTextByQuery(plainExcerpt, query)
          : parsePagefindExcerpt(sub.excerpt),
        isExactMatch: titleExact || excerptExact,
      },
    };
  });

  ranked.sort((a, b) => {
    if (b.subTier !== a.subTier) return b.subTier - a.subTier;
    return a.index - b.index;
  });

  return {
    items: ranked.slice(0, MAX_SUB_RESULTS).map((entry) => entry.item),
    hasExactHeadingMatch,
  };
}

interface InternalRankedEntry {
  item: RankedSearchItem;
  titleMatchIndex: number;
  titleLength: number;
  allTermsInTitle: boolean;
  matchedTermCount: number;
  originalIndex: number;
}

/**
 * 对已加载详情的 Pagefind 候选结果执行「完全匹配优先」二次重排。
 *
 * 分档规则（从高到低）：
 * - Tier 6: 标题与关键词完全相等
 * - Tier 5: 标题以关键词开头
 * - Tier 4: 标题完整包含关键词
 * - Tier 3: 文章子标题完整包含关键词
 * - Tier 2: 正文完整包含关键词（精确短语匹配）
 * - Tier 1: 多词查询时，标题或正文包含全部词项
 * - Tier 0: 部分匹配（按命中词项数 + Pagefind 原始相关性分数排序）
 */
export function rerankPagefindResults(
  candidates: LoadedPagefindCandidate[],
  query: string,
): RankedSearchItem[] {
  const normalizedQuery = normalizeSearchText(query);
  const terms = splitQueryTerms(query);

  const entries: InternalRankedEntry[] = candidates.map((candidate, originalIndex) => {
    const title = candidate.data.meta?.title?.trim() || candidate.data.url;
    const content = candidate.data.content || "";
    const normalizedTitle = normalizeSearchText(title);
    const normalizedContent = normalizeSearchText(content);

    const { items: subResults, hasExactHeadingMatch } = buildRankedSubResults(
      candidate.data.sub_results,
      candidate.data.url,
      title,
      query,
    );

    const titleMatchIndex = normalizedQuery ? normalizedTitle.indexOf(normalizedQuery) : -1;
    const hasExactTitle = Boolean(normalizedQuery) && normalizedTitle === normalizedQuery;
    const hasTitlePrefix =
      Boolean(normalizedQuery) && !hasExactTitle && normalizedTitle.startsWith(normalizedQuery);
    const hasTitleContains = Boolean(normalizedQuery) && titleMatchIndex !== -1;
    const hasExactContent = Boolean(normalizedQuery) && normalizedContent.includes(normalizedQuery);

    const combinedText = `${normalizedTitle} ${normalizedContent}`;
    const matchedTermCount = terms.reduce(
      (count, term) => count + (combinedText.includes(term) ? 1 : 0),
      0,
    );
    const allTermsMatched = terms.length > 1 && matchedTermCount === terms.length;
    const allTermsInTitle =
      terms.length > 1 && terms.every((term) => normalizedTitle.includes(term));

    let matchTier = 0;
    let matchLevel: MatchLevel = "partial";

    if (hasExactTitle) {
      matchTier = 6;
      matchLevel = "exact-title";
    } else if (hasTitlePrefix) {
      matchTier = 5;
      matchLevel = "exact-title";
    } else if (hasTitleContains) {
      matchTier = 4;
      matchLevel = "title";
    } else if (hasExactHeadingMatch) {
      matchTier = 3;
      matchLevel = "exact-heading";
    } else if (hasExactContent) {
      matchTier = 2;
      matchLevel = "exact-content";
    } else if (allTermsMatched) {
      matchTier = 1;
      matchLevel = "all-terms";
    }

    return {
      item: {
        id: candidate.id,
        url: candidate.data.url,
        title,
        titleSegments: highlightTextByQuery(title, query),
        excerptSegments: buildExcerptSegments(content, query, candidate.data.excerpt || ""),
        subResults,
        matchTier,
        matchLevel,
        pagefindScore: candidate.score,
      },
      titleMatchIndex,
      titleLength: normalizedTitle.length,
      allTermsInTitle,
      matchedTermCount,
      originalIndex,
    };
  });

  entries.sort((a, b) => {
    if (b.item.matchTier !== a.item.matchTier) {
      return b.item.matchTier - a.item.matchTier;
    }

    // 标题匹配同档内：匹配位置越靠前、标题越紧凑越靠前
    if (a.item.matchTier >= 4) {
      if (a.titleMatchIndex !== b.titleMatchIndex) {
        return a.titleMatchIndex - b.titleMatchIndex;
      }
      if (a.titleLength !== b.titleLength) {
        return a.titleLength - b.titleLength;
      }
    }

    // 多词全命中同档内：标题全命中优先于正文全命中
    if (a.item.matchTier === 1 && a.allTermsInTitle !== b.allTermsInTitle) {
      return a.allTermsInTitle ? -1 : 1;
    }

    // 部分匹配同档内：命中词项更多者优先
    if (a.item.matchTier === 0 && b.matchedTermCount !== a.matchedTermCount) {
      return b.matchedTermCount - a.matchedTermCount;
    }

    if (b.item.pagefindScore !== a.item.pagefindScore) {
      return b.item.pagefindScore - a.item.pagefindScore;
    }

    return a.originalIndex - b.originalIndex;
  });

  return entries.map((entry) => entry.item);
}
