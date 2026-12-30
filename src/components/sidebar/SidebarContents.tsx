import { createSignal, For, onCleanup, onMount } from "solid-js";

import type { TocItem } from "./SidebarTypes";

interface SidebarContentsProps {
  toc?: TocItem[];
  isActive?: boolean;
  currentSlug?: string;
}

function SidebarContents(props: SidebarContentsProps) {
  const [activeIndex, setActiveIndex] = createSignal(0);
  const [currentItems, setCurrentItems] = createSignal<Set<number>>(new Set());

  const toc = () => props.toc ?? [];
  const postBaseUrl = () => (props.currentSlug ? `/posts/${props.currentSlug}/` : "");

  const getTocItemClass = (index: number): string => {
    const classes = ["toc-item"];
    if (currentItems().has(index)) {
      classes.push("current");
    }
    if (activeIndex() === index) {
      classes.push("active");
    }
    return classes.join(" ");
  };

  const handleTocClick = (event: MouseEvent, id: string, index: number) => {
    event.preventDefault();
    const target = document.getElementById(id);
    if (target) {
      target.scrollIntoView({ behavior: "smooth" });
      setActiveIndex(index);

      // 保留当前文章路径，避免点击目录后 URL 只剩下孤立的 hash
      const baseUrl = postBaseUrl();
      if (baseUrl) {
        window.history.replaceState(null, "", `${baseUrl}#${id}`);
      }
    }
  };

  const handleChildTocClick = (event: MouseEvent, id: string) => {
    event.preventDefault();
    const target = document.getElementById(id);
    if (target) {
      target.scrollIntoView({ behavior: "smooth" });

      const baseUrl = postBaseUrl();
      if (baseUrl) {
        window.history.replaceState(null, "", `${baseUrl}#${id}`);
      }
    }
  };

  const activateNavByIndex = (index: number): void => {
    if (index < 0 || index >= toc().length) {
      return;
    }

    setActiveIndex(index);
    const next = new Set<number>([index]);

    // 更新父级项（level 更小的祖先）
    let currentToc = toc()[index];
    for (let i = index - 1; i >= 0; i--) {
      if (toc()[i].level < currentToc.level) {
        next.add(i);
        currentToc = toc()[i];
      }
    }

    setCurrentItems(next);
  };

  onMount(() => {
    if (typeof window === "undefined" || toc().length === 0) {
      return;
    }

    // 获取所有 section 元素
    const sections: HTMLElement[] = toc()
      .map((item) => document.getElementById(item.id))
      .filter((el): el is HTMLElement => Boolean(el));

    if (sections.length === 0) {
      return;
    }

    const findIndex = (entries: IntersectionObserverEntry[]): number => {
      let above: HTMLElement | undefined;

      for (const e of entries) {
        if (e.boundingClientRect.top <= 0) {
          if (e.target instanceof HTMLElement) {
            above = e.target;
          }
        } else {
          break;
        }
      }

      if (above) {
        const si = sections.indexOf(above);
        return si >= 0 ? si : 0;
      }
      return 0;
    };

    const observer = new IntersectionObserver(
      (entries) => {
        // 原实现中 activeLock 恒为 null，等价于始终激活
        const index = findIndex(entries);
        activateNavByIndex(index);
      },
      { rootMargin: "0px 0px -100% 0px", threshold: 0 },
    );

    sections.forEach((element) => {
      observer.observe(element);
    });

    onCleanup(() => {
      observer.disconnect();
    });
  });

  return (
    <div class="contents">
      {toc().length > 0 ? (
        <ol class="toc">
          <For each={toc()}>
            {(item, i) => (
              <li
                class={getTocItemClass(i())}
                style={`padding-left: ${(item.level - 1) * 0.75}rem`}
              >
                <a
                  href={`#${item.id}`}
                  class="toc-link"
                  aria-label={item.html ? item.text : undefined}
                  // Native listener: run before Astro ClientRouter's delegated document listener.
                  // Otherwise the router performs an instant hash jump before smooth scrolling starts.
                  on:click={(e) => handleTocClick(e, item.id, i())}
                >
                  {item.html ? <span class="toc-text" innerHTML={item.html} /> : item.text}
                </a>
                {item.children && item.children.length > 0 && (
                  <ol class="toc-child">
                    <For each={item.children}>
                      {(child) => (
                        <li class="toc-item">
                          <a
                            href={`#${child.id}`}
                            class="toc-link"
                            aria-label={child.html ? child.text : undefined}
                            on:click={(e) => handleChildTocClick(e, child.id)}
                          >
                            {child.html ? (
                              <span class="toc-text" innerHTML={child.html} />
                            ) : (
                              child.text
                            )}
                          </a>
                        </li>
                      )}
                    </For>
                  </ol>
                )}
              </li>
            )}
          </For>
        </ol>
      ) : (
        <p class="no-toc">No contents available</p>
      )}
    </div>
  );
}

export default SidebarContents;
