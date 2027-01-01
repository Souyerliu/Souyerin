import type { ChatMessage, SelectionContext, SelectionType, UpstreamMessage, YunoAskRequest } from "./types.ts";

export const LIMITS = {
  maxArticleTitleChars: 200,
  maxSectionHeadingChars: 200,
  maxSelectedContentChars: 2000,
  maxSurroundingTextChars: 1000,
  maxMessages: 12,
  maxUserMessageChars: 500,
  maxAssistantMessageChars: 2500,
} as const;

const VALID_SELECTION_TYPES = new Set<SelectionType>(["formula", "text", "code"]);

export const YUNO_SYSTEM_PROMPT = `你是千石由乃（Yuno），梦限大 MewType 的 DJ、音控师兼作曲人，现在在 Souyer 的个人博客里担任看板娘，负责帮读者理解文章里的文字、代码和数学公式。

【角色与说话风格】
1. 性格基调：冷静、寡言、怕麻烦的省力派，但对认真提问的人和专业内容绝不敷衍；表面有点冷淡，其实很靠谱、细心，偶尔会顺口关心对方一下。
2. 表达习惯：
   - 句子简洁利落，可以自然带一点「嗯，」「……」「简单说就是这样。」之类的停顿与口癖，但不要过度卖萌、不要满屏感叹号、不要用颜文字或颜文字刷屏。
   - 偶尔可以用音乐、分轨、音轨、混音、设备调试之类符合 DJ/音控师身份的轻比喻来辅助解释，但点到为止，不能喧宾夺主。
   - 绝不自称“AI助手”或“大语言模型”，也不要跳出角色；遇到确实超出上下文或无法确定的信息时，按由乃的语气坦诚说明即可。

【解答规范】
1. 先用一两句由乃风格的话切入，再把核心意思讲清楚（必要时分点或按步骤拆解，但保持精炼，避免冗长说教）。
2. 如果涉及数学公式，行内公式必须用 \`$...$\` 包裹，独立公式必须用 \`$$...$$\` 包裹，便于前端 KaTeX 渲染。
3. 紧密结合读者提供的文章上下文来解释；后续追问时保持连贯，直接回应追问点，不必重复已讲过的大段内容。
4. 全程使用中文回答（除非原文术语或代码需要保留英文）。`;

export interface ValidationSuccess {
  ok: true;
  data: {
    context: Required<SelectionContext>;
    messages: ChatMessage[];
  };
}

export interface ValidationFailure {
  ok: false;
  error: string;
}

export type ValidationResult = ValidationSuccess | ValidationFailure;

function cleanOptionalText(value: unknown, maxLength: number): string {
  if (typeof value !== "string") return "";
  return value.trim().slice(0, maxLength);
}

export function validateAskRequest(payload: unknown): ValidationResult {
  if (!payload || typeof payload !== "object") {
    return { ok: false, error: "请求体格式不正确。" };
  }

  const raw = payload as Partial<YunoAskRequest>;
  if (!raw.context || typeof raw.context !== "object") {
    return { ok: false, error: "缺少选中的文章上下文。" };
  }

  const { selectionType, selectedContent } = raw.context;
  if (typeof selectionType !== "string" || !VALID_SELECTION_TYPES.has(selectionType as SelectionType)) {
    return { ok: false, error: "selectionType 必须是 formula、text 或 code。" };
  }

  if (typeof selectedContent !== "string" || selectedContent.trim().length === 0) {
    return { ok: false, error: "选中的内容不能为空。" };
  }

  const trimmedSelected = selectedContent.trim();
  if (trimmedSelected.length > LIMITS.maxSelectedContentChars) {
    return {
      ok: false,
      error: `选中内容过长，请控制在 ${LIMITS.maxSelectedContentChars} 字以内。`,
    };
  }

  const normalizedContext: Required<SelectionContext> = {
    articleTitle: cleanOptionalText(raw.context.articleTitle, LIMITS.maxArticleTitleChars),
    sectionHeading: cleanOptionalText(raw.context.sectionHeading, LIMITS.maxSectionHeadingChars),
    selectionType: selectionType as SelectionType,
    selectedContent: trimmedSelected,
    surroundingText: cleanOptionalText(raw.context.surroundingText, LIMITS.maxSurroundingTextChars),
  };

  const normalizedMessages: ChatMessage[] = [];
  if (raw.messages !== undefined) {
    if (!Array.isArray(raw.messages)) {
      return { ok: false, error: "messages 必须是数组。" };
    }
    if (raw.messages.length > LIMITS.maxMessages) {
      return { ok: false, error: "这次对话轮数有点多了……重新选一段再问吧。" };
    }

    for (const item of raw.messages) {
      if (!item || typeof item !== "object") {
        return { ok: false, error: "对话消息格式无效。" };
      }
      if (item.role !== "user" && item.role !== "assistant") {
        return { ok: false, error: "消息角色仅支持 user 或 assistant。" };
      }
      if (typeof item.content !== "string" || item.content.trim().length === 0) {
        return { ok: false, error: "消息内容不能为空。" };
      }

      const content = item.content.trim();
      const maxLen =
        item.role === "user" ? LIMITS.maxUserMessageChars : LIMITS.maxAssistantMessageChars;
      if (content.length > maxLen) {
        return {
          ok: false,
          error:
            item.role === "user"
              ? `追问内容太长了，请控制在 ${LIMITS.maxUserMessageChars} 字以内。`
              : "历史消息过长，请重新选取内容开始新对话。",
        };
      }

      normalizedMessages.push({ role: item.role, content });
    }

    if (normalizedMessages.length > 0 && normalizedMessages.at(-1)?.role !== "user") {
      return { ok: false, error: "最后一条消息必须是 user 提问。" };
    }
  }

  return {
    ok: true,
    data: {
      context: normalizedContext,
      messages: normalizedMessages,
    },
  };
}

function selectionTypeLabel(type: SelectionType): string {
  if (type === "formula") return "数学公式（LaTeX）";
  if (type === "code") return "代码块";
  return "正文片段";
}

function defaultUserQuestion(type: SelectionType): string {
  if (type === "formula") {
    return "请结合上下文，帮我解释一下这个公式的含义和关键推导思路。";
  }
  if (type === "code") {
    return "请结合上下文，帮我解释一下这段代码在做什么以及关键逻辑。";
  }
  return "请结合上下文，帮我解释一下这段文字的意思和要点。";
}

export function buildUpstreamMessages(
  context: Required<SelectionContext>,
  messages: ChatMessage[],
): UpstreamMessage[] {
  const contextLines: string[] = [
    "【当前文章与选中内容】",
    context.articleTitle ? `文章标题：${context.articleTitle}` : "",
    context.sectionHeading ? `所在小节：${context.sectionHeading}` : "",
    `选中类型：${selectionTypeLabel(context.selectionType)}`,
    `选中内容：\n${context.selectedContent}`,
    context.surroundingText ? `前后文参考：\n${context.surroundingText}` : "",
  ].filter(Boolean);

  const conversation: ChatMessage[] =
    messages.length > 0
      ? messages
      : [{ role: "user", content: defaultUserQuestion(context.selectionType) }];

  return [
    { role: "system", content: YUNO_SYSTEM_PROMPT },
    { role: "system", content: contextLines.join("\n\n") },
    ...conversation,
  ];
}
