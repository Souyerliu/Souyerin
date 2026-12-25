import { describe, expect, it } from "vitest";
import {
  buildExcerptSegments,
  highlightTextByQuery,
  parsePagefindExcerpt,
  rerankPagefindResults,
  type LoadedPagefindCandidate,
} from "./pagefindRanking";

function createCandidate(
  overrides: Partial<LoadedPagefindCandidate> & {
    id: string;
    title: string;
    content: string;
    url?: string;
    excerpt?: string;
    sub_results?: { title: string; url: string; excerpt: string }[];
  },
): LoadedPagefindCandidate {
  const url = overrides.url ?? `/posts/${overrides.id}/`;
  return {
    id: overrides.id,
    score: overrides.score ?? 1,
    data: {
      url,
      content: overrides.content,
      excerpt: overrides.excerpt ?? overrides.content.slice(0, 80),
      meta: { title: overrides.title },
      sub_results: overrides.sub_results,
    },
  };
}

describe("rerankPagefindResults", () => {
  it("将完全匹配结果排在更高 Pagefind 分数的部分匹配之前", () => {
    const candidates: LoadedPagefindCandidate[] = [
      createCandidate({
        id: "partial-high-score",
        score: 9.8,
        title: "线性代数复习笔记",
        content: "这篇文章主要讲解线性空间与矩阵分解，以及回归测试的基础概念。",
      }),
      createCandidate({
        id: "exact-body",
        score: 2.1,
        title: "机器学习入门记录",
        content: "本文通过最小二乘法推导了线性回归的参数估计过程。",
      }),
      createCandidate({
        id: "exact-title",
        score: 1.5,
        title: "线性回归",
        content: "线性回归是最基础的监督学习模型之一。",
      }),
      createCandidate({
        id: "title-contains",
        score: 3.0,
        title: "从零推导线性回归与正则化",
        content: "详细推导梯度下降求解过程。",
      }),
    ];

    const ranked = rerankPagefindResults(candidates, "线性回归");

    expect(ranked.map((item) => item.id)).toEqual([
      "exact-title",
      "title-contains",
      "exact-body",
      "partial-high-score",
    ]);
    expect(ranked[0]?.matchLevel).toBe("exact-title");
    expect(ranked[1]?.matchLevel).toBe("title");
    expect(ranked[2]?.matchLevel).toBe("exact-content");
    expect(ranked[3]?.matchLevel).toBe("partial");
  });

  it("标题前缀匹配优先于标题中间包含，子标题精确匹配优先于正文精确匹配", () => {
    const candidates: LoadedPagefindCandidate[] = [
      createCandidate({
        id: "body-match",
        score: 8,
        title: "后端笔记",
        content: "这里记录了 Docker Compose 的常用命令。",
      }),
      createCandidate({
        id: "heading-match",
        score: 2,
        title: "部署流水线",
        content: "容器编排部分使用 Docker Compose 启动服务。",
        sub_results: [
          {
            title: "使用 Docker Compose 编排",
            url: "/posts/heading-match/#docker-compose",
            excerpt: "容器编排部分使用 <mark>Docker</mark> <mark>Compose</mark>",
          },
        ],
      }),
      createCandidate({
        id: "title-middle",
        score: 5,
        title: "在 Linux 上使用 Docker Compose 部署博客",
        content: "实战步骤",
      }),
      createCandidate({
        id: "title-prefix",
        score: 1,
        title: "Docker Compose 实战指南",
        content: "实战步骤",
      }),
    ];

    const ranked = rerankPagefindResults(candidates, "docker compose");

    expect(ranked.map((item) => item.id)).toEqual([
      "title-prefix",
      "title-middle",
      "heading-match",
      "body-match",
    ]);
  });

  it("多词查询时，完整短语 > 全词命中（标题优先于正文） > 部分词命中", () => {
    const candidates: LoadedPagefindCandidate[] = [
      createCandidate({
        id: "partial-one-term",
        score: 10,
        title: "Astro 路由配置",
        content: "介绍 Astro 静态路由和动态参数。",
      }),
      createCandidate({
        id: "all-terms-body",
        score: 4,
        title: "博客性能优化",
        content: "本项目基于 Astro 构建，使用 Pagefind 实现静态搜索。",
      }),
      createCandidate({
        id: "all-terms-title",
        score: 2,
        title: "Astro 博客接入 Pagefind 指南",
        content: "步骤说明",
      }),
      createCandidate({
        id: "exact-phrase-body",
        score: 1,
        title: "站内搜索踩坑",
        content: "对比了多种方案后最终选择了 Astro Pagefind 集成。",
      }),
    ];

    const ranked = rerankPagefindResults(candidates, "astro pagefind");

    expect(ranked.map((item) => item.id)).toEqual([
      "exact-phrase-body",
      "all-terms-title",
      "all-terms-body",
      "partial-one-term",
    ]);
  });

  it("过滤与主页面重复的根 sub_result，并优先保留精确命中的子标题", () => {
    const candidates: LoadedPagefindCandidate[] = [
      createCandidate({
        id: "post-1",
        score: 5,
        title: "搜索优化",
        url: "/posts/post-1/",
        content: "正文包含精确排序说明。",
        sub_results: [
          {
            title: "搜索优化",
            url: "/posts/post-1/",
            excerpt: "重复的根条目",
          },
          {
            title: "背景介绍",
            url: "/posts/post-1/#bg",
            excerpt: "普通章节",
          },
          {
            title: "精确排序实现",
            url: "/posts/post-1/#exact",
            excerpt: "这里讲解精确排序算法",
          },
        ],
      }),
    ];

    const ranked = rerankPagefindResults(candidates, "精确排序");

    expect(ranked[0]?.subResults.map((sub) => sub.url)).toEqual([
      "/posts/post-1/#exact",
      "/posts/post-1/#bg",
    ]);
    expect(ranked[0]?.subResults[0]?.isExactMatch).toBe(true);
  });
});

describe("highlight & excerpt helpers", () => {
  it("highlightTextByQuery 能大小写不敏感地高亮完整关键词", () => {
    const segments = highlightTextByQuery("Hello Pagefind World", "pagefind");
    expect(segments).toEqual([
      { text: "Hello ", highlighted: false },
      { text: "Pagefind", highlighted: true },
      { text: " World", highlighted: false },
    ]);
  });

  it("parsePagefindExcerpt 安全解析 mark 标签并解码常见实体", () => {
    const segments = parsePagefindExcerpt("使用 &lt;<mark>Pagefind</mark>&gt; &amp; Astro");
    expect(segments).toEqual([
      { text: "使用 <", highlighted: false },
      { text: "Pagefind", highlighted: true },
      { text: "> & Astro", highlighted: false },
    ]);
  });

  it("buildExcerptSegments 在正文精确命中时围绕精确短语截取摘要", () => {
    const longContent = `${"无关前导内容".repeat(20)}这里讲解线性回归的核心推导过程${"无关后续内容".repeat(20)}`;
    const segments = buildExcerptSegments(longContent, "线性回归", "fallback <mark>线性</mark>");

    expect(segments.some((s) => s.highlighted && s.text === "线性回归")).toBe(true);
    expect(segments.map((s) => s.text).join("")).toContain("这里讲解线性回归的核心推导过程");
  });
});
