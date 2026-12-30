import { cleanup, fireEvent, render } from "@solidjs/testing-library";
import { afterEach, describe, expect, it, vi } from "vitest";

import SidebarContents from "./SidebarContents";

class IntersectionObserverStub {
  disconnect(): void {}
  observe(): void {}
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("SidebarContents", () => {
  it("prevents ClientRouter from jumping before starting smooth scrolling", () => {
    vi.stubGlobal("IntersectionObserver", IntersectionObserverStub);
    const scrollIntoView = vi.fn();
    const heading = document.createElement("h2");
    heading.id = "details";
    heading.scrollIntoView = scrollIntoView;
    document.body.append(heading);

    let routerSawPreventedClick = false;
    const clientRouterListener = (event: MouseEvent) => {
      if ((event.target as Element).closest(".toc-link")) {
        routerSawPreventedClick = event.defaultPrevented;
      }
    };
    document.addEventListener("click", clientRouterListener);

    const { getByRole } = render(() => (
      <SidebarContents toc={[{ id: "details", text: "Details", level: 2 }]} />
    ));
    fireEvent.click(getByRole("link", { name: "Details" }));

    expect(routerSawPreventedClick).toBe(true);
    expect(scrollIntoView).toHaveBeenCalledWith({ behavior: "smooth" });

    document.removeEventListener("click", clientRouterListener);
    heading.remove();
  });

  it("renders KaTeX HTML in TOC links and updates URL hash with fixed heading slug on click", () => {
    vi.stubGlobal("IntersectionObserver", IntersectionObserverStub);
    const scrollIntoView = vi.fn();
    const heading = document.createElement("h1");
    heading.id = "2k因子设计";
    heading.scrollIntoView = scrollIntoView;
    document.body.append(heading);

    const replaceStateSpy = vi.spyOn(window.history, "replaceState");

    const rendered = render(() => (
      <SidebarContents
        currentSlug="mathematics/test-post"
        toc={[
          {
            id: "2k因子设计",
            text: "2k因子设计",
            html: '<span class="katex"><span class="katex-html">2^k</span></span>因子设计',
            level: 1,
          },
        ]}
      />
    ));

    const link = rendered.getByRole("link", { name: "2k因子设计" });
    expect(link.getAttribute("href")).toBe("#2k因子设计");
    expect(rendered.container.querySelector(".toc-link .katex")).not.toBeNull();

    fireEvent.click(link);
    expect(scrollIntoView).toHaveBeenCalledWith({ behavior: "smooth" });
    expect(replaceStateSpy).toHaveBeenCalledWith(
      null,
      "",
      "/posts/mathematics/test-post/#2k因子设计",
    );

    heading.remove();
  });
});
