import { For, Index, Show, createEffect, createSignal, onCleanup, onMount } from "solid-js";
import {
  DEFAULT_YUNO_AI_ENDPOINT,
  YunoApiError,
  askYunoStream,
  type YunoChatMessage,
} from "@/toolkit/yuno-ai-client";
import {
  extractContextFromElement,
  extractContextFromRange,
  findArticleContentRoot,
  resolvePickTarget,
  type PickedTarget,
  type YunoSelectionContext,
  type YunoSelectionType,
} from "@/toolkit/yuno-ai-extract";
import { renderYunoMarkdown } from "@/toolkit/yuno-ai-render";

const YUNO_MODEL_ID = 2;
const MAX_TOTAL_MESSAGES = 12;
const MAX_SELECTED_CHARS = 1950;
const MAX_SURROUNDING_CHARS = 950;
const MAX_FOLLOWUP_USER_CHARS = 490;
const MIN_PANEL_WIDTH = 300;
const MIN_PANEL_HEIGHT = 280;
const DEFAULT_PANEL_WIDTH = 400;
const DEFAULT_PANEL_HEIGHT = 480;
const MIN_SCALE = 0.8;
const MAX_SCALE = 1.4;
const SCALE_STEP = 0.1;

const QUICK_FOLLOWUPS: Record<YunoSelectionType, string[]> = {
  formula: ["一步步推导", "举个例子", "符号含义"],
  code: ["拆解逻辑", "边界情况", "运行示例"],
  text: ["通俗解释", "举个例子", "结合前文"],
};

type PickMode = "none" | "initial" | "followup";
type ResizeDirection = "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";

interface HighlightRect {
  top: number;
  left: number;
  width: number;
  height: number;
  label: string;
}

interface CandidateSelection {
  id: number;
  context: YunoSelectionContext;
  element?: Element;
  range?: Range;
  rect: HighlightRect;
}

interface TriggerPos {
  top: number;
  left: number;
}

interface PanelGeometry {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface UiMessage {
  role: "user" | "assistant";
  content: string;
  hidden?: boolean;
}

interface Live2dSayWindow extends Window {
  souyerLive2dSay?: (text: string, durationMs?: number) => void;
}

function selectionLabel(type: YunoSelectionType): string {
  if (type === "formula") return "公式";
  if (type === "code") return "代码";
  return "正文";
}

function defaultInitialPrompt(type: YunoSelectionType, count: number): string {
  if (count > 1) {
    return "请结合上下文，把选中的这几处内容串联起来解释一下它们的含义与关系。";
  }
  if (type === "formula") return "请结合上下文解释一下这个公式的含义和关键推导思路。";
  if (type === "code") return "请结合上下文解释一下这段代码在做什么以及关键逻辑。";
  return "请结合上下文解释一下这段文字的意思和要点。";
}

function sayAsYuno(text: string, durationMs = 4000): void {
  const win = window as Live2dSayWindow;
  win.souyerLive2dSay?.(text, durationMs);
}

function isInsideUi(target: EventTarget | null): boolean {
  if (!(target instanceof Node)) return false;
  const el = target.nodeType === 1 ? (target as Element) : target.parentElement;
  return Boolean(el?.closest("#yuno-ai-root, #waifu, #waifu-toggle"));
}

function readCurrentModelId(): number {
  const stored = Number.parseInt(localStorage.getItem("modelId") || "", 10);
  return Number.isNaN(stored) ? 1 : stored;
}

function isWaifuVisible(): boolean {
  const waifu = document.getElementById("waifu");
  if (!waifu) return false;
  if (waifu.classList.contains("waifu-hidden")) return false;
  return getComputedStyle(waifu).display !== "none";
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

function toHighlightRect(domRect: DOMRect, label: string): HighlightRect {
  return {
    top: domRect.top - 4,
    left: domRect.left - 6,
    width: Math.max(domRect.width + 12, 24),
    height: Math.max(domRect.height + 8, 22),
    label,
  };
}

function mergeCandidatesToContext(items: CandidateSelection[]): YunoSelectionContext {
  const first = items[0].context;
  if (items.length === 1) return first;

  const hasFormula = items.some((item) => item.context.selectionType === "formula");
  const hasCode = items.some((item) => item.context.selectionType === "code");
  const selectionType: YunoSelectionType = hasFormula ? "formula" : hasCode ? "code" : "text";

  const selectedContent = items
    .map((item, idx) => `[${idx + 1} · ${selectionLabel(item.context.selectionType)}]\n${item.context.selectedContent}`)
    .join("\n\n")
    .slice(0, MAX_SELECTED_CHARS);

  const headings = Array.from(
    new Set(items.map((item) => item.context.sectionHeading).filter(Boolean)),
  ).join(" / ");

  const surroundingText = items
    .map((item) => item.context.surroundingText)
    .filter(Boolean)
    .join("\n")
    .slice(0, MAX_SURROUNDING_CHARS);

  return {
    articleTitle: first.articleTitle,
    sectionHeading: headings.slice(0, 180),
    selectionType,
    selectedContent,
    surroundingText,
  };
}

function buildFollowUpMessage(text: string, attached: CandidateSelection[]): string {
  const cleanText = text.trim();
  if (attached.length === 0) {
    return cleanText.slice(0, MAX_FOLLOWUP_USER_CHARS);
  }
  const question = cleanText || "请结合下面补充选中的内容继续解释。";
  const prefix = `${question}\n\n【补充选区】\n`;
  const remaining = Math.max(60, MAX_FOLLOWUP_USER_CHARS - prefix.length);
  const perItemLimit = Math.max(40, Math.floor(remaining / attached.length) - 10);
  const snippet = attached
    .map((item, idx) => `[${idx + 1}] ${item.context.selectedContent.slice(0, perItemLimit)}`)
    .join("\n");
  return `${prefix}${snippet}`.slice(0, MAX_FOLLOWUP_USER_CHARS);
}

function computeTriggerPos(): TriggerPos {
  const waifu = document.getElementById("waifu");
  if (waifu) {
    const rect = waifu.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      return {
        top: clamp(rect.top + 52, 64, window.innerHeight - 60),
        left: clamp(rect.left - 8, 12, window.innerWidth - 140),
      };
    }
  }
  const rootSize = Number.parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  const waifuRight = window.innerWidth >= 1440 ? 16 * rootSize : rootSize;
  const waifuLeft = window.innerWidth - waifuRight - 300;
  return {
    top: Math.max(64, window.innerHeight - 248),
    left: Math.max(12, waifuLeft - 8),
  };
}

function computeDefaultPanelGeometry(): PanelGeometry {
  const width = Math.min(DEFAULT_PANEL_WIDTH, window.innerWidth - 48);
  const height = Math.min(DEFAULT_PANEL_HEIGHT, window.innerHeight - 120);
  const waifu = document.getElementById("waifu");
  let preferredLeft = window.innerWidth - width - 328;
  if (waifu) {
    const rect = waifu.getBoundingClientRect();
    if (rect.width > 0) {
      preferredLeft = rect.left - width - 20;
    }
  }
  return {
    left: clamp(preferredLeft, 16, Math.max(16, window.innerWidth - width - 16)),
    top: clamp(window.innerHeight - height - 48, 64, Math.max(64, window.innerHeight - height - 16)),
    width,
    height,
  };
}

export interface YunoAiAssistantProps {
  endpoint?: string;
}

export default function YunoAiAssistant(props: YunoAiAssistantProps) {
  const endpoint = () => props.endpoint || DEFAULT_YUNO_AI_ENDPOINT;

  const [available, setAvailable] = createSignal(false);
  const [pickMode, setPickMode] = createSignal<PickMode>("none");
  const [panelOpen, setPanelOpen] = createSignal(false);
  const [hoverHighlight, setHoverHighlight] = createSignal<HighlightRect | null>(null);
  const [candidates, setCandidates] = createSignal<CandidateSelection[]>([]);
  const [context, setContext] = createSignal<YunoSelectionContext | null>(null);
  const [messages, setMessages] = createSignal<UiMessage[]>([]);
  const [inputValue, setInputValue] = createSignal("");
  const [streaming, setStreaming] = createSignal(false);
  const [errorText, setErrorText] = createSignal("");
  const [triggerPos, setTriggerPos] = createSignal<TriggerPos>({ top: 520, left: 820 });
  const [panelGeo, setPanelGeo] = createSignal<PanelGeometry>({
    left: 480,
    top: 180,
    width: DEFAULT_PANEL_WIDTH,
    height: DEFAULT_PANEL_HEIGHT,
  });
  const [panelScale, setPanelScale] = createSignal(1);
  const [draggingOrResizing, setDraggingOrResizing] = createSignal(false);

  let activeAbort: AbortController | null = null;
  let lastPath = "";
  let hoveredTarget: PickedTarget | null = null;
  let pointerDownPos: { x: number; y: number } | null = null;
  let suppressNextClick = false;
  let messagesEndRef: HTMLDivElement | null = null;
  let hasCustomGeometry = false;
  let nextCandidateId = 1;

  const isPicking = () => pickMode() !== "none";

  const abortActiveStream = () => {
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    setStreaming(false);
  };

  const clearPickingState = () => {
    setPickMode("none");
    setHoverHighlight(null);
    setCandidates([]);
    hoveredTarget = null;
  };

  const resetSession = () => {
    abortActiveStream();
    clearPickingState();
    setPanelOpen(false);
    setContext(null);
    setMessages([]);
    setInputValue("");
    setErrorText("");
  };

  const clampPanelIntoViewport = () => {
    setPanelGeo((geo) => {
      const maxWidth = Math.max(MIN_PANEL_WIDTH, Math.min(860, window.innerWidth - 32));
      const maxHeight = Math.max(MIN_PANEL_HEIGHT, Math.min(820, window.innerHeight - 80));
      const width = clamp(geo.width, MIN_PANEL_WIDTH, maxWidth);
      const height = clamp(geo.height, MIN_PANEL_HEIGHT, maxHeight);
      const left = clamp(geo.left, 12, Math.max(12, window.innerWidth - width - 12));
      const top = clamp(geo.top, 56, Math.max(56, window.innerHeight - height - 12));
      return { left, top, width, height };
    });
  };

  const refreshCandidateRects = () => {
    setCandidates((prev) =>
      prev.map((item) => {
        if (item.element) {
          return {
            ...item,
            rect: toHighlightRect(
              item.element.getBoundingClientRect(),
              selectionLabel(item.context.selectionType),
            ),
          };
        }
        if (item.range) {
          const domRect = item.range.getBoundingClientRect();
          if (domRect.width > 0 || domRect.height > 0) {
            return {
              ...item,
              rect: toHighlightRect(domRect, selectionLabel(item.context.selectionType)),
            };
          }
        }
        return item;
      }),
    );
  };

  const syncAvailability = () => {
    if (typeof window === "undefined" || typeof document === "undefined") return;
    const currentPath = window.location.pathname;
    if (lastPath && lastPath !== currentPath) {
      resetSession();
    }
    lastPath = currentPath;

    const onPostPage = currentPath.startsWith("/posts/");
    const isDesktop = window.innerWidth >= 1024;
    const isYuno = readCurrentModelId() === YUNO_MODEL_ID;
    const hasReadableContent = onPostPage && findArticleContentRoot(document) !== null;
    const nextAvailable = onPostPage && isDesktop && isYuno && hasReadableContent && isWaifuVisible();

    if (!nextAvailable && available()) {
      resetSession();
    }
    setAvailable(nextAvailable);
    if (isDesktop) {
      setTriggerPos(computeTriggerPos());
      if (!hasCustomGeometry) {
        setPanelGeo(computeDefaultPanelGeometry());
      } else {
        clampPanelIntoViewport();
      }
    }
  };

  const scrollToBottom = () => {
    requestAnimationFrame(() => {
      if (typeof messagesEndRef?.scrollIntoView === "function") {
        messagesEndRef.scrollIntoView({ behavior: "smooth", block: "end" });
      }
    });
  };

  const sendToYuno = async (
    targetContext: YunoSelectionContext,
    history: UiMessage[],
  ) => {
    abortActiveStream();
    setErrorText("");
    setStreaming(true);

    const apiMessages: YunoChatMessage[] = history.map((item) => ({
      role: item.role,
      content: item.content,
    }));

    setMessages([...history, { role: "assistant", content: "" }]);
    scrollToBottom();
    sayAsYuno("嗯，我看看……", 3000);

    const controller = new AbortController();
    activeAbort = controller;

    try {
      await askYunoStream({
        endpoint: endpoint(),
        context: targetContext,
        messages: apiMessages,
        signal: controller.signal,
        onDelta: (delta) => {
          setMessages((prev) => {
            if (prev.length === 0) return prev;
            const next = [...prev];
            const last = next[next.length - 1];
            if (last && last.role === "assistant") {
              next[next.length - 1] = { ...last, content: last.content + delta };
            }
            return next;
          });
          scrollToBottom();
        },
      });
    } catch (error) {
      if (controller.signal.aborted) {
        return;
      }
      const message =
        error instanceof YunoApiError
          ? error.message
          : "连接不太稳定……稍微等一下再重试吧。";
      setErrorText(message);
      setMessages((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.role === "assistant" && last.content.trim().length === 0) {
          return prev.slice(0, -1);
        }
        return prev;
      });
      sayAsYuno("唔，线路有点卡……", 3500);
    } finally {
      if (activeAbort === controller) {
        activeAbort = null;
      }
      setStreaming(false);
    }
  };

  const startExplanation = (items: CandidateSelection[]) => {
    if (items.length === 0) return;
    const merged = mergeCandidatesToContext(items);
    clearPickingState();
    setContext(merged);
    if (!hasCustomGeometry) {
      setPanelGeo(computeDefaultPanelGeometry());
    }
    setPanelOpen(true);
    setInputValue("");

    const initialHistory: UiMessage[] = [
      {
        role: "user",
        content: defaultInitialPrompt(merged.selectionType, items.length),
        hidden: true,
      },
    ];
    void sendToYuno(merged, initialHistory);
  };

  const addCandidate = (
    extracted: YunoSelectionContext,
    rect: HighlightRect,
    element?: Element,
    range?: Range,
  ) => {
    setCandidates((prev) => {
      if (element && prev.some((item) => item.element === element)) {
        return prev;
      }
      const id = nextCandidateId;
      nextCandidateId += 1;
      return [...prev, { id, context: extracted, element, range, rect }];
    });
  };

  const removeCandidate = (id: number) => {
    setCandidates((prev) => prev.filter((item) => item.id !== id));
  };

  const handleFollowUp = (questionText?: string) => {
    const activeContext = context();
    if (!activeContext || streaming()) return;

    const attached = pickMode() === "followup" ? candidates() : [];
    const rawText = questionText ?? inputValue();
    if (!rawText.trim() && attached.length === 0) return;

    const currentHistory = messages();
    if (currentHistory.length >= MAX_TOTAL_MESSAGES) {
      setErrorText("本轮追问已达上限，请点击「重选」。");
      return;
    }

    const composed = buildFollowUpMessage(rawText, attached);
    setInputValue("");
    if (pickMode() === "followup") {
      clearPickingState();
    }

    const nextHistory: UiMessage[] = [...currentHistory, { role: "user", content: composed }];
    void sendToYuno(activeContext, nextHistory);
  };

  const confirmPicking = () => {
    const locked = candidates();
    if (locked.length === 0) return;
    if (pickMode() === "initial") {
      startExplanation(locked);
    } else if (pickMode() === "followup") {
      handleFollowUp();
    }
  };

  const handleRetry = () => {
    const activeContext = context();
    if (!activeContext || streaming()) return;
    const current = messages();
    const cleaned =
      current.length > 0 && current[current.length - 1]?.role === "assistant"
        ? current.slice(0, -1)
        : current;
    if (cleaned.length === 0) return;
    void sendToYuno(activeContext, cleaned);
  };

  const toggleInitialPicking = () => {
    if (pickMode() === "initial") {
      clearPickingState();
      return;
    }
    setCandidates([]);
    setHoverHighlight(null);
    hoveredTarget = null;
    setPanelOpen(false);
    setPickMode("initial");
  };

  const toggleFollowUpPicking = () => {
    if (pickMode() === "followup") {
      clearPickingState();
      return;
    }
    setCandidates([]);
    setHoverHighlight(null);
    hoveredTarget = null;
    setPickMode("followup");
  };

  const adjustScale = (delta: number) => {
    setPanelScale((prev) =>
      Math.round(clamp(prev + delta, MIN_SCALE, MAX_SCALE) * 10) / 10,
    );
  };

  const startDragPanel = (event: PointerEvent) => {
    if (event.button !== 0) return;
    const target = event.target as HTMLElement | null;
    if (target?.closest("button, input, textarea")) return;

    event.preventDefault();
    hasCustomGeometry = true;
    setDraggingOrResizing(true);

    const startX = event.clientX;
    const startY = event.clientY;
    const startGeo = panelGeo();

    const onMove = (moveEvent: PointerEvent) => {
      const dx = moveEvent.clientX - startX;
      const dy = moveEvent.clientY - startY;
      setPanelGeo({
        ...startGeo,
        left: clamp(startGeo.left + dx, 12, Math.max(12, window.innerWidth - startGeo.width - 12)),
        top: clamp(startGeo.top + dy, 56, Math.max(56, window.innerHeight - startGeo.height - 12)),
      });
    };

    const onUp = () => {
      setDraggingOrResizing(false);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  const startResizePanel = (direction: ResizeDirection, event: PointerEvent) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();

    hasCustomGeometry = true;
    setDraggingOrResizing(true);

    const startX = event.clientX;
    const startY = event.clientY;
    const startGeo = panelGeo();
    const maxWidth = Math.max(MIN_PANEL_WIDTH, Math.min(860, window.innerWidth - 32));
    const maxHeight = Math.max(MIN_PANEL_HEIGHT, Math.min(820, window.innerHeight - 80));

    const onMove = (moveEvent: PointerEvent) => {
      const dx = moveEvent.clientX - startX;
      const dy = moveEvent.clientY - startY;

      let { left, top, width, height } = startGeo;

      if (direction.includes("e")) {
        width = clamp(startGeo.width + dx, MIN_PANEL_WIDTH, Math.min(maxWidth, window.innerWidth - startGeo.left - 12));
      }
      if (direction.includes("w")) {
        const nextWidth = clamp(startGeo.width - dx, MIN_PANEL_WIDTH, Math.min(maxWidth, startGeo.left + startGeo.width - 12));
        left = startGeo.left + (startGeo.width - nextWidth);
        width = nextWidth;
      }
      if (direction.includes("s")) {
        height = clamp(startGeo.height + dy, MIN_PANEL_HEIGHT, Math.min(maxHeight, window.innerHeight - startGeo.top - 12));
      }
      if (direction.includes("n")) {
        const nextHeight = clamp(startGeo.height - dy, MIN_PANEL_HEIGHT, Math.min(maxHeight, startGeo.top + startGeo.height - 56));
        top = startGeo.top + (startGeo.height - nextHeight);
        height = nextHeight;
      }

      setPanelGeo({ left, top, width, height });
    };

    const onUp = () => {
      setDraggingOrResizing(false);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  createEffect(() => {
    if (isPicking()) {
      document.body.classList.add("yuno-ai-picking");
    } else {
      document.body.classList.remove("yuno-ai-picking");
    }
  });

  onMount(() => {
    syncAvailability();

    const handleStateEvent = () => syncAvailability();
    const handleResize = () => {
      syncAvailability();
      if (candidates().length > 0) {
        refreshCandidateRects();
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (!isPicking()) return;
      if (event.key === "Escape") {
        event.preventDefault();
        clearPickingState();
        return;
      }
      if (event.key === "Enter" && candidates().length > 0) {
        const activeTag = (document.activeElement as HTMLElement | null)?.tagName?.toLowerCase();
        if (activeTag === "textarea" || activeTag === "input") return;
        event.preventDefault();
        confirmPicking();
      }
    };

    const handleMouseMove = (event: MouseEvent) => {
      if (!isPicking()) return;
      if (pointerDownPos) {
        if (Math.hypot(event.clientX - pointerDownPos.x, event.clientY - pointerDownPos.y) > 6) {
          hoveredTarget = null;
          setHoverHighlight(null);
          return;
        }
      }
      if (isInsideUi(event.target)) {
        hoveredTarget = null;
        setHoverHighlight(null);
        return;
      }
      const root = findArticleContentRoot(document);
      if (!root) {
        hoveredTarget = null;
        setHoverHighlight(null);
        return;
      }
      const picked = resolvePickTarget(event.target as Node | null, root);
      hoveredTarget = picked;
      if (!picked || candidates().some((item) => item.element === picked.element)) {
        setHoverHighlight(null);
        return;
      }
      setHoverHighlight(
        toHighlightRect(picked.element.getBoundingClientRect(), selectionLabel(picked.selectionType)),
      );
    };

    const handleMouseDown = (event: MouseEvent) => {
      if (!isPicking() || event.button !== 0 || isInsideUi(event.target)) return;
      pointerDownPos = { x: event.clientX, y: event.clientY };
    };

    const handleMouseUp = (event: MouseEvent) => {
      if (!isPicking() || event.button !== 0 || isInsideUi(event.target)) {
        pointerDownPos = null;
        return;
      }
      const root = findArticleContentRoot(document);
      if (!root) {
        pointerDownPos = null;
        return;
      }

      const moved =
        pointerDownPos &&
        Math.hypot(event.clientX - pointerDownPos.x, event.clientY - pointerDownPos.y) > 6;
      pointerDownPos = null;

      if (moved) {
        suppressNextClick = true;
        window.setTimeout(() => {
          suppressNextClick = false;
        }, 0);
        const selection = window.getSelection();
        if (selection && selection.rangeCount > 0 && !selection.isCollapsed) {
          const range = selection.getRangeAt(0).cloneRange();
          const extracted = extractContextFromRange(range, root, document);
          if (extracted) {
            const rect = toHighlightRect(
              range.getBoundingClientRect(),
              selectionLabel(extracted.selectionType),
            );
            selection.removeAllRanges();
            addCandidate(extracted, rect, undefined, range);
          }
        }
      }
    };

    const handleClick = (event: MouseEvent) => {
      if (!isPicking() || isInsideUi(event.target)) return;
      if (suppressNextClick) {
        suppressNextClick = false;
        event.preventDefault();
        event.stopPropagation();
        return;
      }
      const root = findArticleContentRoot(document);
      if (!root) return;

      const target = hoveredTarget ?? resolvePickTarget(event.target as Node | null, root);
      if (!target) return;

      event.preventDefault();
      event.stopPropagation();

      const extracted = extractContextFromElement(target, root, document);
      if (extracted) {
        addCandidate(
          extracted,
          toHighlightRect(
            target.element.getBoundingClientRect(),
            selectionLabel(extracted.selectionType),
          ),
          target.element,
        );
      }
    };

    const handleDoubleClick = (event: MouseEvent) => {
      if (!isPicking() || candidates().length === 0) return;
      const targetNode = event.target instanceof Node ? event.target : null;
      if (!targetNode) return;
      const matched = candidates().find(
        (item) => item.element && item.element.contains(targetNode),
      );
      if (matched) {
        event.preventDefault();
        event.stopPropagation();
        removeCandidate(matched.id);
      }
    };

    const handleScroll = () => {
      if (!isPicking()) return;
      if (hoveredTarget) {
        setHoverHighlight(
          toHighlightRect(
            hoveredTarget.element.getBoundingClientRect(),
            selectionLabel(hoveredTarget.selectionType),
          ),
        );
      }
      if (candidates().length > 0) {
        refreshCandidateRects();
      }
    };

    window.addEventListener("live2d:state-change", handleStateEvent);
    window.addEventListener("resize", handleResize);
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("scroll", handleScroll, { passive: true, capture: true });
    document.addEventListener("astro:page-load", handleStateEvent);
    document.addEventListener("astro:after-swap", handleStateEvent);
    document.addEventListener("mousemove", handleMouseMove, true);
    document.addEventListener("mousedown", handleMouseDown, true);
    document.addEventListener("mouseup", handleMouseUp, true);
    document.addEventListener("click", handleClick, true);
    document.addEventListener("dblclick", handleDoubleClick, true);

    const observer = new MutationObserver(() => syncAvailability());
    observer.observe(document.body, { childList: true, subtree: true });

    const intervalId = window.setInterval(syncAvailability, 500);

    onCleanup(() => {
      abortActiveStream();
      document.body.classList.remove("yuno-ai-picking");
      window.removeEventListener("live2d:state-change", handleStateEvent);
      window.removeEventListener("resize", handleResize);
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("scroll", handleScroll, true);
      document.removeEventListener("astro:page-load", handleStateEvent);
      document.removeEventListener("astro:after-swap", handleStateEvent);
      document.removeEventListener("mousemove", handleMouseMove, true);
      document.removeEventListener("mousedown", handleMouseDown, true);
      document.removeEventListener("mouseup", handleMouseUp, true);
      document.removeEventListener("click", handleClick, true);
      document.removeEventListener("dblclick", handleDoubleClick, true);
      observer.disconnect();
      window.clearInterval(intervalId);
    });
  });

  const canFollowUp = () =>
    Boolean(context()) && !streaming() && messages().length < MAX_TOTAL_MESSAGES;

  const canSendFollowUp = () =>
    canFollowUp() &&
    (Boolean(inputValue().trim()) || (pickMode() === "followup" && candidates().length > 0));

  const visibleMessages = () => messages().filter((msg) => !msg.hidden);

  return (
    <div id="yuno-ai-root">
      <Show when={available()}>
        <button
          type="button"
          class={`yuno-ai-trigger${pickMode() === "initial" ? " is-picking" : ""}`}
          style={{
            top: `${triggerPos().top}px`,
            left: `${triggerPos().left}px`,
          }}
          onClick={toggleInitialPicking}
          aria-pressed={pickMode() === "initial"}
        >
          <span class="yuno-ai-trigger-dot" />
          <span>{pickMode() === "initial" ? "取消选取" : "问问 Yuno AI"}</span>
        </button>
      </Show>

      <Show when={isPicking()}>
        <div class="yuno-ai-pick-banner" role="status">
          <span class="yuno-ai-pick-count">
            {pickMode() === "followup" ? "追问选区" : "已选"} {candidates().length}
          </span>
          <Show when={candidates().length > 0}>
            <button
              type="button"
              class="yuno-ai-pick-confirm"
              onClick={confirmPicking}
            >
              发送
            </button>
            <button
              type="button"
              class="yuno-ai-pick-cancel"
              onClick={() => setCandidates([])}
            >
              清空
            </button>
          </Show>
          <button
            type="button"
            class="yuno-ai-pick-cancel"
            onClick={clearPickingState}
          >
            退出
          </button>
        </div>
      </Show>

      <Show when={isPicking() && hoverHighlight()}>
        {(rect) => (
          <div
            class="yuno-ai-highlight-box"
            style={{
              top: `${rect().top}px`,
              left: `${rect().left}px`,
              width: `${rect().width}px`,
              height: `${rect().height}px`,
            }}
          >
            <span class="yuno-ai-highlight-badge">{rect().label}</span>
          </div>
        )}
      </Show>

      <Show when={isPicking() && candidates().length > 0}>
        <Index each={candidates()}>
          {(locked, index) => (
            <div
              class="yuno-ai-candidate-box"
              style={{
                top: `${locked().rect.top}px`,
                left: `${locked().rect.left}px`,
                width: `${locked().rect.width}px`,
                height: `${locked().rect.height}px`,
              }}
              onDblClick={(event) => {
                event.preventDefault();
                event.stopPropagation();
                removeCandidate(locked().id);
              }}
            >
              <span class="yuno-ai-candidate-badge">
                #{index + 1} {locked().rect.label}
              </span>
            </div>
          )}
        </Index>
      </Show>

      <Show when={available() && panelOpen() && context()}>
        {(activeCtx) => (
          <section
            class={`yuno-ai-panel${draggingOrResizing() ? " is-interacting" : ""}`}
            style={{
              left: `${panelGeo().left}px`,
              top: `${panelGeo().top}px`,
              width: `${panelGeo().width}px`,
              height: `${panelGeo().height}px`,
              "--yuno-scale": String(panelScale()),
            }}
            aria-label="Yuno AI 解答浮层"
          >
            <div class="yuno-ai-resize-handle is-n" onPointerDown={(e) => startResizePanel("n", e)} />
            <div class="yuno-ai-resize-handle is-s" onPointerDown={(e) => startResizePanel("s", e)} />
            <div class="yuno-ai-resize-handle is-e" onPointerDown={(e) => startResizePanel("e", e)} />
            <div class="yuno-ai-resize-handle is-w" onPointerDown={(e) => startResizePanel("w", e)} />
            <div class="yuno-ai-resize-handle is-ne" onPointerDown={(e) => startResizePanel("ne", e)} />
            <div class="yuno-ai-resize-handle is-nw" onPointerDown={(e) => startResizePanel("nw", e)} />
            <div class="yuno-ai-resize-handle is-se" onPointerDown={(e) => startResizePanel("se", e)} />
            <div class="yuno-ai-resize-handle is-sw" onPointerDown={(e) => startResizePanel("sw", e)} />

            <header
              class="yuno-ai-header is-draggable"
              onPointerDown={startDragPanel}
            >
              <div class="yuno-ai-title-group">
                <span class="yuno-ai-trigger-dot" />
                <h2 class="yuno-ai-title">千石由乃 · AI</h2>
                <Show when={streaming()}>
                  <span class="yuno-ai-subtitle">思考中…</span>
                </Show>
              </div>
              <div class="yuno-ai-header-actions">
                <div class="yuno-ai-zoom-group" aria-label="缩放比例">
                  <button
                    type="button"
                    class="yuno-ai-zoom-btn"
                    disabled={panelScale() <= MIN_SCALE}
                    onClick={() => adjustScale(-SCALE_STEP)}
                  >
                    −
                  </button>
                  <button
                    type="button"
                    class="yuno-ai-zoom-value"
                    onClick={() => setPanelScale(1)}
                  >
                    {Math.round(panelScale() * 100)}%
                  </button>
                  <button
                    type="button"
                    class="yuno-ai-zoom-btn"
                    disabled={panelScale() >= MAX_SCALE}
                    onClick={() => adjustScale(SCALE_STEP)}
                  >
                    +
                  </button>
                </div>
                <button
                  type="button"
                  class="yuno-ai-icon-btn"
                  onClick={toggleInitialPicking}
                >
                  重选
                </button>
                <button
                  type="button"
                  class="yuno-ai-icon-btn"
                  onClick={() => {
                    abortActiveStream();
                    if (pickMode() === "followup") clearPickingState();
                    setPanelOpen(false);
                  }}
                >
                  关闭
                </button>
              </div>
            </header>

            <div class="yuno-ai-quote">
              <div class="yuno-ai-quote-meta">
                <span class="yuno-ai-type-tag">
                  {selectionLabel(activeCtx().selectionType)}
                </span>
                <Show when={activeCtx().sectionHeading}>
                  <span>{activeCtx().sectionHeading}</span>
                </Show>
              </div>
              <p class="yuno-ai-quote-text">{activeCtx().selectedContent}</p>
            </div>

            <div class="yuno-ai-messages">
              <For each={visibleMessages()}>
                {(msg, index) => (
                  <Show
                    when={msg.role === "assistant"}
                    fallback={<div class="yuno-ai-msg is-user">{msg.content}</div>}
                  >
                    <div class="yuno-ai-msg is-assistant">
                      <div innerHTML={renderYunoMarkdown(msg.content)} />
                      <Show when={streaming() && index() === visibleMessages().length - 1}>
                        <span class="yuno-ai-streaming-dot" />
                      </Show>
                    </div>
                  </Show>
                )}
              </For>

              <Show when={errorText()}>
                <div class="yuno-ai-error">
                  <span>{errorText()}</span>
                  <button
                    type="button"
                    class="yuno-ai-icon-btn"
                    onClick={handleRetry}
                  >
                    重试
                  </button>
                </div>
              </Show>

              <div
                ref={(el) => {
                  messagesEndRef = el;
                }}
              />
            </div>

            <Show when={canFollowUp() && visibleMessages().length <= 2}>
              <div class="yuno-ai-quick-chips">
                <For each={QUICK_FOLLOWUPS[activeCtx().selectionType]}>
                  {(chip) => (
                    <button
                      type="button"
                      class="yuno-ai-chip"
                      onClick={() => handleFollowUp(chip)}
                    >
                      {chip}
                    </button>
                  )}
                </For>
              </div>
            </Show>

            <Show when={pickMode() === "followup" && candidates().length > 0}>
              <div class="yuno-ai-attachments">
                <For each={candidates()}>
                  {(item, index) => (
                    <span class="yuno-ai-attach-chip">
                      <span>
                        #{index() + 1} {item.rect.label}
                      </span>
                      <button
                        type="button"
                        class="yuno-ai-attach-remove"
                        aria-label="移除选区"
                        onClick={() => removeCandidate(item.id)}
                      >
                        ×
                      </button>
                    </span>
                  )}
                </For>
              </div>
            </Show>

            <form
              class="yuno-ai-footer"
              onSubmit={(event) => {
                event.preventDefault();
                handleFollowUp();
              }}
            >
              <button
                type="button"
                class={`yuno-ai-attach-btn${pickMode() === "followup" ? " is-active" : ""}`}
                disabled={!canFollowUp()}
                onClick={toggleFollowUpPicking}
              >
                {pickMode() === "followup" ? "选区中" : "+ 选区"}
              </button>
              <textarea
                class="yuno-ai-input"
                rows={1}
                placeholder={
                  messages().length >= MAX_TOTAL_MESSAGES
                    ? "已达追问上限"
                    : "继续追问…"
                }
                value={inputValue()}
                disabled={streaming() || messages().length >= MAX_TOTAL_MESSAGES}
                onInput={(event) => setInputValue(event.currentTarget.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    handleFollowUp();
                  }
                }}
              />
              <Show
                when={streaming()}
                fallback={
                  <button
                    type="submit"
                    class="yuno-ai-send-btn"
                    disabled={!canSendFollowUp()}
                  >
                    发送
                  </button>
                }
              >
                <button
                  type="button"
                  class="yuno-ai-send-btn is-stop"
                  onClick={abortActiveStream}
                >
                  停止
                </button>
              </Show>
            </form>
          </section>
        )}
      </Show>
    </div>
  );
}
