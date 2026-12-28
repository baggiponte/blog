// Theme toggle, ⌘K search, code block buttons, copy page, rotating bio.
import { parseSearchIndex, type SearchEntry, search } from "../lib/search.ts";
import { element, find } from "./dom.ts";

// ---- theme --------------------------------------------------------------
// Base.astro applies the saved theme before the first paint; this only flips and saves it.
const root = document.documentElement;
find(".theme-toggle").addEventListener("click", () => {
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  try {
    localStorage.setItem("theme", next);
  } catch {
    // Private windows and blocked storage: the choice lasts until the page is left.
  }
});

// ---- search -------------------------------------------------------------
const searchTrigger = find("[data-search-open]", document, HTMLButtonElement);
const searchKbd = searchTrigger.querySelector<HTMLElement>("[data-search-kbd]");
const isApple = /mac|iphone|ipad|ipod/i.test(navigator.platform || navigator.userAgent);
if (searchKbd !== null && !isApple) {
  searchKbd.textContent = "Ctrl K";
}

const modal = find("[data-search]");
const modalBox = find(".search-box", modal);
const input = find("input", modal, HTMLInputElement);
const results = find("[role=listbox]", modal);
// Fetched on first open and kept; dropped on failure so the next open tries again.
let index: Promise<SearchEntry[]> | undefined;
let entries: SearchEntry[] = [];
let selected = 0;
let searchOpener: HTMLElement | null = null;

async function loadIndex(): Promise<SearchEntry[]> {
  const response = await fetch("/search.json");
  if (!response.ok) {
    throw new Error(`/search.json: ${response.status}`);
  }
  // Built by pages/search.json.ts from the same type in the same build.
  return parseSearchIndex(await response.json());
}

function showNotice(text: string): void {
  input.removeAttribute("aria-activedescendant");
  results.replaceChildren(element("p", { className: "empty", textContent: text }));
}

function render(): void {
  const hits = search(entries, input.value);
  if (hits.length === 0) {
    showNotice("nothing yet. maybe i should write that one.");
    return;
  }
  selected = Math.min(selected, hits.length - 1);
  results.replaceChildren(
    ...hits.map((hit, i) => {
      const option = element(
        "a",
        { href: hit.url, id: `search-hit-${i}`, role: "option" },
        hit.title,
        element("small", {}, hit.date),
      );
      option.setAttribute("aria-selected", String(i === selected));
      return option;
    }),
  );
  // Screen readers announce the highlighted result while focus stays in the box.
  input.setAttribute("aria-activedescendant", `search-hit-${selected}`);
}

async function openSearch(): Promise<void> {
  searchOpener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  modal.hidden = false;
  input.value = "";
  selected = 0;
  input.focus();
  index ??= loadIndex();
  try {
    entries = await index;
  } catch {
    index = undefined;
    showNotice("search is unavailable right now. try again in a bit.");
    return;
  }
  render();
}

function closeSearch(): void {
  modal.hidden = true;
  const target = searchOpener !== null && searchOpener.isConnected ? searchOpener : searchTrigger;
  searchOpener = null;
  target.focus();
}

searchTrigger.addEventListener("click", () => {
  void openSearch();
});
input.addEventListener("input", () => {
  selected = 0;
  render();
});
// A click on the backdrop, outside the box, closes the palette.
modal.addEventListener("click", event => {
  if (event.target === modal) {
    closeSearch();
  }
});
document.addEventListener("keydown", event => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    if (modal.hidden) {
      void openSearch();
    } else {
      closeSearch();
    }
    return;
  }
  if (modal.hidden) {
    return;
  }
  const links = results.querySelectorAll("a");
  switch (event.key) {
    case "Escape":
      event.preventDefault();
      closeSearch();
      break;
    case "Tab": {
      const focusables = [...modalBox.querySelectorAll<HTMLElement>("input, a[href], button:not([disabled])")];
      if (focusables.length <= 1) {
        event.preventDefault();
        input.focus();
        break;
      }
      const first = focusables[0];
      const last = focusables.at(-1);
      if (first === undefined || last === undefined) {
        break;
      }
      if (event.shiftKey && (document.activeElement === first || !modalBox.contains(document.activeElement))) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
      break;
    }
    case "ArrowDown":
    case "ArrowUp":
      event.preventDefault();
      // Wraps around at both ends.
      selected = (selected + (event.key === "ArrowDown" ? 1 : links.length - 1)) % Math.max(links.length, 1);
      render();
      break;
    case "Enter": {
      const link = links[selected];
      if (link !== undefined) {
        location.href = link.href;
      }
      break;
    }
    default:
      break;
  }
});

// ---- code blocks --------------------------------------------------------
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

// Shows "copied" (or "failed") on the element for a moment, then its label again.
function flash(target: HTMLElement, label: string, copied: boolean): void {
  target.textContent = copied ? "copied" : "failed";
  target.classList.add("done");
  setTimeout(() => {
    target.textContent = label;
    target.classList.remove("done");
  }, 1400);
}

for (const figure of document.querySelectorAll<HTMLElement>("figure.code")) {
  const pre = find("pre", figure);
  const wrap = element("button", { type: "button", className: "code-btn", textContent: "wrap" });
  const copy = element("button", { type: "button", className: "code-btn", textContent: "copy" });
  wrap.setAttribute("aria-pressed", "false");
  find("figcaption", figure).append(wrap, copy);

  // The fade on the right edge shows while there is code left to scroll to.
  const edge = (): void => {
    const hidden = pre.scrollLeft + pre.clientWidth < pre.scrollWidth - 2;
    figure.classList.toggle("more", !figure.classList.contains("wrapped") && hidden);
  };
  wrap.addEventListener("click", () => {
    const wrapped = figure.classList.toggle("wrapped");
    wrap.setAttribute("aria-pressed", String(wrapped));
    wrap.textContent = wrapped ? "unwrap" : "wrap";
    edge();
  });
  copy.addEventListener("click", () => {
    void copyText(pre.innerText).then(copied => flash(copy, "copy", copied));
  });
  pre.addEventListener("scroll", edge, { passive: true });
  new ResizeObserver(edge).observe(pre);
}

// ---- copy page ----------------------------------------------------------
const copyPage = document.querySelector<HTMLElement>("[data-copy-page]");
if (copyPage !== null) {
  const main = find(".cp-main", copyPage, HTMLButtonElement);
  const label = find("span", main);
  const more = find(".cp-more", copyPage, HTMLButtonElement);
  const menu = find(".cp-menu", copyPage);
  const items = [...menu.querySelectorAll<HTMLElement>("[role=menuitem]")];
  const source = copyPage.dataset.copyPage ?? "";
  // Fetched early so the click handler can write to the clipboard soon enough for Safari, which only allows it
  // shortly after the click. A failed fetch shows as a failed copy.
  const markdown = fetch(source).then(async response => (response.ok ? response.text() : null));
  const setMenu = (open: boolean): void => {
    menu.hidden = !open;
    more.setAttribute("aria-expanded", String(open));
  };
  const copyMarkdown = async (): Promise<void> => {
    const text = await markdown.catch(() => null);
    flash(label, "copy page", text !== null && (await copyText(text)));
  };
  main.addEventListener("click", () => {
    void copyMarkdown();
  });
  more.addEventListener("click", event => {
    // The document listener below would close the menu again straight away.
    event.stopPropagation();
    // `hidden` can also be "until-found"; any hidden state opens the menu.
    setMenu(menu.hidden !== false);
  });
  more.addEventListener("keydown", event => {
    if (event.key === "ArrowDown" && menu.hidden !== false) {
      event.preventDefault();
      setMenu(true);
      items[0]?.focus();
    }
  });
  find("[data-act=copy]", menu).addEventListener("click", () => {
    setMenu(false);
    void copyMarkdown();
  });
  document.addEventListener("click", event => {
    if (!(event.target instanceof Node && copyPage.contains(event.target))) {
      setMenu(false);
    }
  });
  document.addEventListener("keydown", event => {
    if (menu.hidden !== false) {
      return;
    }
    if (event.key === "Escape") {
      setMenu(false);
      more.focus();
      return;
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (items.length === 0) {
        return;
      }
      const current = items.findIndex(item => item === document.activeElement);
      let next: number;
      if (current < 0) {
        next = event.key === "ArrowDown" ? 0 : items.length - 1;
      } else {
        const delta = event.key === "ArrowDown" ? 1 : items.length - 1;
        next = (current + delta) % items.length;
      }
      items[next]?.focus();
    }
  });
}

// ---- rotating bio -------------------------------------------------------
const lately = document.querySelector<HTMLElement>("[data-lately]");
// index.astro writes the phrases from content/lately.md here as a JSON array of strings.
const parsedLately: unknown = JSON.parse(lately?.dataset.lately ?? "[]");
const lines = Array.isArray(parsedLately)
  ? parsedLately.filter((line): line is string => typeof line === "string")
  : [];
if (lately !== null && lines.length > 1 && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
  let current = 0;
  setInterval(() => {
    lately.classList.add("swap");
    setTimeout(() => {
      current = (current + 1) % lines.length;
      lately.textContent = lines[current] ?? "";
      lately.classList.remove("swap");
    }, 300);
  }, 5000);
}
