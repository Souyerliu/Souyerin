import { createEffect, createMemo, createSignal, For, onCleanup, onMount, Show } from "solid-js";

import { currentLocale, getT } from "@/i18n";
import {
  MAX_RERANK_CANDIDATES,
  RECOMMENDED_PAGEFIND_RANKING,
  rerankPagefindResults,
  type HighlightSegment,
  type MatchLevel,
  type PagefindModule,
  type RankedSearchItem,
} from "@/toolkit/search/pagefindRanking";
import { lockBodyScroll } from "@/toolkit/ui/scrollLock";

const isDev = import.meta.env.DEV;
const searchPanelTransitionMs = 350;
const searchDebounceMs = 180;
const pageSize = 10;

function isEditableTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;

  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement ||
    target.isContentEditable
  );
}

function resolveThemeFromRoot(): "light" | "dark" {
  if (typeof document === "undefined") return "light";
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function isPagefindModule(value: unknown): value is PagefindModule {
  return (
    typeof value === "object" &&
    value !== null &&
    "search" in value &&
    typeof value.search === "function"
  );
}

let pagefindModulePromise: Promise<PagefindModule> | null = null;

async function loadPagefindModule(): Promise<PagefindModule> {
  if (!pagefindModulePromise) {
    const bundleUrl = "/pagefind/pagefind.js";
    pagefindModulePromise = (async () => {
      const loaded: unknown = await import(/* @vite-ignore */ bundleUrl);
      if (!isPagefindModule(loaded)) {
        throw new Error("Pagefind module does not expose a search() function.");
      }
      if (typeof loaded.options === "function") {
        await loaded.options({
          ranking: RECOMMENDED_PAGEFIND_RANKING,
        });
      }
      if (typeof loaded.init === "function") {
        await loaded.init();
      }
      return loaded;
    })().catch((error) => {
      pagefindModulePromise = null;
      throw error;
    });
  }
  return pagefindModulePromise;
}

interface SearchPageProps {
  selector?: string | HTMLElement;
  showSearch?: boolean;
}

function HighlightedText(props: { segments: HighlightSegment[] }) {
  return (
    <For each={props.segments}>
      {(segment) => (
        <Show when={segment.highlighted} fallback={segment.text}>
          <mark>{segment.text}</mark>
        </Show>
      )}
    </For>
  );
}

function SearchPage(props: SearchPageProps) {
  const t = getT(currentLocale);

  const [internalVisible, setInternalVisible] = createSignal(false);
  const [rendered, setRendered] = createSignal(false);
  const [animatedVisible, setAnimatedVisible] = createSignal(false);
  const [pagefindTheme, setPagefindTheme] = createSignal<"light" | "dark">("light");
  const [mounted, setMounted] = createSignal(false);

  const [query, setQuery] = createSignal("");
  const [results, setResults] = createSignal<RankedSearchItem[]>([]);
  const [totalRawCount, setTotalRawCount] = createSignal(0);
  const [visibleCount, setVisibleCount] = createSignal(pageSize);
  const [activeIndex, setActiveIndex] = createSignal(-1);
  const [isSearching, setIsSearching] = createSignal(false);
  const [hasSearched, setHasSearched] = createSignal(false);
  const [loadError, setLoadError] = createSignal(false);

  let panelElement: HTMLDivElement | null = null;
  let inputElement: HTMLInputElement | null = null;
  let hideTimeoutId: number | null = null;
  let debounceTimeoutId: number | null = null;
  let searchSeq = 0;

  const visible = () => (props.selector ? internalVisible() : Boolean(props.showSearch));
  const visibleResults = createMemo(() => results().slice(0, visibleCount()));
  const hasMoreResults = createMemo(() => results().length > visibleCount());

  function clearHideTimeout() {
    if (hideTimeoutId === null || typeof window === "undefined") return;
    window.clearTimeout(hideTimeoutId);
    hideTimeoutId = null;
  }

  function clearDebounceTimeout() {
    if (debounceTimeoutId === null || typeof window === "undefined") return;
    window.clearTimeout(debounceTimeoutId);
    debounceTimeoutId = null;
  }

  function openSearch() {
    if (props.selector) {
      setInternalVisible(true);
    }
  }

  function closeSearch() {
    if (props.selector) {
      setInternalVisible(false);
    }
  }

  function toggleVisibility() {
    if (props.selector) {
      setInternalVisible((v) => !v);
    }
  }

  function focusSearchInput() {
    if (typeof window === "undefined" || isDev) return;

    window.requestAnimationFrame(() => {
      inputElement?.focus();
    });
  }

  function resolveMatchBadge(level: MatchLevel): string | null {
    switch (level) {
      case "exact-title":
      case "title":
        return t("search.badgeTitleMatch");
      case "exact-heading":
      case "exact-content":
        return t("search.badgeExactMatch");
      default:
        return null;
    }
  }

  async function executeSearch(rawQuery: string) {
    const trimmed = rawQuery.trim();
    const currentSeq = ++searchSeq;

    if (!trimmed) {
      setResults([]);
      setTotalRawCount(0);
      setVisibleCount(pageSize);
      setActiveIndex(-1);
      setIsSearching(false);
      setHasSearched(false);
      setLoadError(false);
      return;
    }

    setIsSearching(true);
    setLoadError(false);

    try {
      const pagefind = await loadPagefindModule();
      const response = await pagefind.search(trimmed);

      if (currentSeq !== searchSeq) return;

      const rawList = response.results ?? [];
      setTotalRawCount(rawList.length);

      const candidatePool = rawList.slice(0, MAX_RERANK_CANDIDATES);
      const loaded = await Promise.all(
        candidatePool.map(async (entry) => ({
          id: entry.id,
          score: entry.score,
          data: await entry.data(),
        })),
      );

      if (currentSeq !== searchSeq) return;

      const ranked = rerankPagefindResults(loaded, trimmed);
      setResults(ranked);
      setVisibleCount(pageSize);
      setActiveIndex(ranked.length > 0 ? 0 : -1);
      setHasSearched(true);
    } catch (error) {
      if (currentSeq !== searchSeq) return;
      console.warn("Pagefind 搜索执行失败：", error);
      setResults([]);
      setTotalRawCount(0);
      setActiveIndex(-1);
      setHasSearched(true);
      setLoadError(true);
    } finally {
      if (currentSeq === searchSeq) {
        setIsSearching(false);
      }
    }
  }

  function handleInputChange(nextValue: string) {
    setQuery(nextValue);
    clearDebounceTimeout();

    if (!nextValue.trim()) {
      void executeSearch("");
      return;
    }

    if (typeof window === "undefined") {
      void executeSearch(nextValue);
      return;
    }

    debounceTimeoutId = window.setTimeout(() => {
      debounceTimeoutId = null;
      void executeSearch(nextValue);
    }, searchDebounceMs);
  }

  function handleClearQuery() {
    clearDebounceTimeout();
    setQuery("");
    void executeSearch("");
    inputElement?.focus();
  }

  function scrollActiveResultIntoView(index: number) {
    if (!panelElement || index < 0) return;
    const activeEl = panelElement.querySelector<HTMLElement>(
      `[data-search-result-index="${index}"]`,
    );
    activeEl?.scrollIntoView({ block: "nearest" });
  }

  function handleInputKeydown(event: KeyboardEvent) {
    const items = visibleResults();

    if (event.key === "ArrowDown") {
      if (items.length === 0) return;
      event.preventDefault();
      const next = activeIndex() < items.length - 1 ? activeIndex() + 1 : 0;
      setActiveIndex(next);
      scrollActiveResultIntoView(next);
      return;
    }

    if (event.key === "ArrowUp") {
      if (items.length === 0) return;
      event.preventDefault();
      const next = activeIndex() > 0 ? activeIndex() - 1 : items.length - 1;
      setActiveIndex(next);
      scrollActiveResultIntoView(next);
      return;
    }

    if (event.key === "Enter") {
      const current = items[activeIndex()];
      if (current) {
        event.preventDefault();
        closeSearch();
        window.location.assign(current.url);
      }
    }
  }

  onMount(() => {
    setMounted(true);

    // 监听 selector 点击
    let element: HTMLElement | null = null;

    if (props.selector) {
      if (typeof props.selector === "string") {
        element = document.querySelector(props.selector);
      } else if (props.selector instanceof HTMLElement) {
        element = props.selector;
      }

      if (element) {
        element.addEventListener("click", toggleVisibility);
      } else {
        console.warn("Invalid selector provided for PagefindSearch component.");
      }
    }

    const handleKeydown = (event: KeyboardEvent) => {
      const isSearchShortcut =
        (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k" && !event.altKey;

      if (isSearchShortcut && !isEditableTarget(event.target)) {
        event.preventDefault();
        openSearch();
        focusSearchInput();
        return;
      }

      if (event.key === "Escape") {
        closeSearch();
      }
    };

    window.addEventListener("keydown", handleKeydown);

    const root = document.documentElement;
    const syncPagefindTheme = () => {
      setPagefindTheme(resolveThemeFromRoot());
    };
    syncPagefindTheme();

    const observer = new MutationObserver(syncPagefindTheme);
    observer.observe(root, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    onCleanup(() => {
      clearHideTimeout();
      clearDebounceTimeout();
      element?.removeEventListener("click", toggleVisibility);
      window.removeEventListener("keydown", handleKeydown);
      observer.disconnect();
    });
  });

  // 打开/关闭的渲染时序（延迟卸载以完成过渡动画）
  createEffect(() => {
    clearHideTimeout();

    if (visible()) {
      setRendered(true);

      if (typeof window === "undefined") {
        setAnimatedVisible(true);
      } else {
        const frameId = window.requestAnimationFrame(() => {
          setAnimatedVisible(true);
        });
        onCleanup(() => window.cancelAnimationFrame(frameId));
      }
    } else {
      setAnimatedVisible(false);

      if (typeof window === "undefined") {
        setRendered(false);
      } else {
        const currentTimeoutId = window.setTimeout(() => {
          setRendered(false);
          hideTimeoutId = null;
        }, searchPanelTransitionMs);

        hideTimeoutId = currentTimeoutId;
        onCleanup(() => {
          window.clearTimeout(currentTimeoutId);
          if (hideTimeoutId === currentTimeoutId) {
            hideTimeoutId = null;
          }
        });
      }
    }
  });

  // 打开时聚焦搜索输入框，并预热 Pagefind 索引
  createEffect(() => {
    if (!visible()) return;
    focusSearchInput();
    if (!isDev) {
      void loadPagefindModule().catch(() => {
        // 首次输入时再展示错误提示，避免打扰打开体验
      });
    }
  });

  // 打开时锁定 body 滚动
  createEffect(() => {
    if (typeof document === "undefined" || !visible()) return;

    const release = lockBodyScroll(document, {
      innerWidth: window.innerWidth,
      getComputedPaddingInlineEnd: () => window.getComputedStyle(document.body).paddingInlineEnd,
    });

    onCleanup(release);
  });

  return (
    <div
      class={`search-shell ${animatedVisible() ? "search-shell-visible" : ""}`}
      hidden={!rendered()}
      aria-hidden={!animatedVisible()}
      data-pf-theme={pagefindTheme()}
      data-search-ready={mounted() ? "true" : undefined}
    >
      <button
        type="button"
        class="search-overlay"
        aria-label="Close search overlay"
        onclick={closeSearch}
      ></button>

      <div
        ref={(el) => (panelElement = el)}
        class="pagefind-panel"
        role="dialog"
        aria-modal="true"
        aria-label="Search"
      >
        <div class="search-panel__ornament" aria-hidden="true">
          <span class="search-panel__icon i-ri-search-line"></span>
          <span class="search-panel__glow"></span>
        </div>

        <button
          type="button"
          class="search-panel__close"
          onclick={closeSearch}
          aria-label="Close search"
          aria-controls="pagefind-results-region"
        >
          <span class="i-ri-close-line"></span>
        </button>

        <div class="search-panel__body">
          {isDev ? (
            <div class="dev-tip">
              {t("search.devModeSkipped")}
              <br />
              {t("search.buildHint")}
            </div>
          ) : (
            <div class="pagefind-component-shell" data-testid="pagefind-component-shell">
              <div class="pagefind-component-header">
                <div class="search-input-wrap">
                  <span class="search-input-icon i-ri-search-line" aria-hidden="true"></span>
                  <input
                    ref={(el) => (inputElement = el)}
                    type="search"
                    class="search-input"
                    data-testid="search-input"
                    value={query()}
                    placeholder={t("search.placeholder")}
                    aria-label={t("search.placeholder")}
                    aria-controls="pagefind-results-region"
                    autocomplete="off"
                    spellcheck={false}
                    onInput={(event) => handleInputChange(event.currentTarget.value)}
                    onKeyDown={handleInputKeydown}
                  />
                  <Show when={query().length > 0}>
                    <button
                      type="button"
                      class="search-clear-btn"
                      aria-label={t("search.clear")}
                      onclick={handleClearQuery}
                    >
                      <span class="i-ri-close-circle-line" aria-hidden="true"></span>
                    </button>
                  </Show>
                </div>
              </div>

              <div
                class="pagefind-component-results"
                id="pagefind-results-region"
                data-testid="pagefind-results-region"
                role="region"
                aria-live="polite"
              >
                <Show when={loadError()}>
                  <div class="search-empty-state">{t("search.loadFailed")}</div>
                </Show>

                <Show when={!loadError() && isSearching()}>
                  <div class="search-summary" data-testid="search-summary">
                    {t("search.searching")}
                  </div>
                </Show>

                <Show when={!loadError() && !isSearching() && hasSearched()}>
                  <div class="search-summary" data-testid="search-summary">
                    {results().length > 0
                      ? t("search.resultSummary", {
                          count: totalRawCount(),
                          query: query().trim(),
                        })
                      : t("search.noResults", { query: query().trim() })}
                  </div>
                </Show>

                <Show when={!loadError() && !isSearching() && !hasSearched()}>
                  <div class="search-empty-state">{t("search.idleHint")}</div>
                </Show>

                <Show when={!loadError() && visibleResults().length > 0}>
                  <ol class="search-results-list" data-testid="search-results">
                    <For each={visibleResults()}>
                      {(item, index) => {
                        const badge = resolveMatchBadge(item.matchLevel);
                        return (
                          <li
                            class={`search-result-card ${activeIndex() === index() ? "search-result-card--active" : ""}`}
                            data-search-result-index={index()}
                            data-match-level={item.matchLevel}
                            onMouseEnter={() => setActiveIndex(index())}
                          >
                            <div class="search-result-header">
                              <a href={item.url} class="search-result-title" onclick={closeSearch}>
                                <HighlightedText segments={item.titleSegments} />
                              </a>
                              <Show when={badge}>
                                {(label) => <span class="search-match-badge">{label()}</span>}
                              </Show>
                            </div>

                            <Show when={item.excerptSegments.length > 0}>
                              <p class="search-result-excerpt">
                                <HighlightedText segments={item.excerptSegments} />
                              </p>
                            </Show>

                            <Show when={item.subResults.length > 0}>
                              <ul class="search-subresults">
                                <For each={item.subResults}>
                                  {(sub) => (
                                    <li class="search-subresult-item">
                                      <a
                                        href={sub.url}
                                        class="search-subresult-link"
                                        onclick={closeSearch}
                                      >
                                        <span class="search-subresult-title">
                                          <HighlightedText segments={sub.titleSegments} />
                                        </span>
                                        <Show when={sub.excerptSegments.length > 0}>
                                          <span class="search-subresult-excerpt">
                                            <HighlightedText segments={sub.excerptSegments} />
                                          </span>
                                        </Show>
                                      </a>
                                    </li>
                                  )}
                                </For>
                              </ul>
                            </Show>
                          </li>
                        );
                      }}
                    </For>
                  </ol>
                </Show>

                <Show when={hasMoreResults()}>
                  <button
                    type="button"
                    class="search-load-more"
                    onclick={() => setVisibleCount((prev) => prev + pageSize)}
                  >
                    {t("search.loadMore", {
                      remaining: results().length - visibleCount(),
                    })}
                  </button>
                </Show>
              </div>

              <div class="pagefind-component-footer">
                <div class="search-keyboard-hints" aria-hidden="true">
                  <span class="search-hint-item">
                    <kbd class="search-kbd">↑</kbd>
                    <kbd class="search-kbd">↓</kbd>
                    <span>{t("search.hintNavigate")}</span>
                  </span>
                  <span class="search-hint-item">
                    <kbd class="search-kbd">Enter</kbd>
                    <span>{t("search.hintOpen")}</span>
                  </span>
                  <span class="search-hint-item">
                    <kbd class="search-kbd">Esc</kbd>
                    <span>{t("search.hintClose")}</span>
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default SearchPage;
