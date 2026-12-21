// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One search field for everything (Ctrl+K): notes, chats, documents, sources, todos and code. Hits show while typing, a few
// per group; Enter opens the first one. The server answers from its index, so a hit is never older than the last save.
import { api } from "./api.js";
import { isApplePlatform } from "./chat-actions.js";
import { appendAll } from "./dom-append.js";
import { isModalActive } from "./dialogs.js";
import { onLocaleChange, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const GROUPS = [
  ["note", "nav.notes", "Notes"],
  ["chat", "nav.chats", "Chats"],
  ["document", "nav.documents", "Documents"],
  ["source", "nav.sources", "Sources"],
  ["todo", "nav.todos", "Todos"],
  ["code", "search.group_code", "Code"],
];
const DEBOUNCE_MS = 150;

export class Search {
  // go(hit) opens the hit in its own area.
  constructor(go, { onOpenView, onCloseView, router } = {}) {
    this.go = go;
    this.onOpenView = onOpenView;
    this.onCloseView = onCloseView;
    this.timer = null;
    this.abort = null;
    this.active = false;
    this.rawHits = [];
    this.query = "";
    this.kind = "all";
    this.view = $("view-search");
    this.input = $("search-input");
    this.results = $("search-results");
    this.count = $("search-count");
    this.wire();
    router?.onNavigate?.((target) => {
      if (target?.section !== "search" && $("app")?.dataset.section !== "search") {
        this.deactivate();
      }
    });
    router?.on?.("section:change", ({ to } = {}) => {
      if (to !== "search") {
        this.deactivate();
      }
    });
    router?.on?.("search:notice", (msg) => this.notice(msg || ""));
    onLocaleChange(() => this.renderHits());
  }

  wire() {
    if (isApplePlatform()) {
      const btn = $("search-open");
      const kbd = btn?.querySelector(".nav-kbd");
      if (kbd) {
        kbd.textContent = "\u2318K";
      }
      btn?.setAttribute("aria-keyshortcuts", "Meta+K");
    }
    document.addEventListener("keydown", (ev) => {
      if (ev.defaultPrevented || isModalActive()) {
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        this.open();
      } else if (ev.key === "Escape" && $("app")?.dataset.section === "search") {
        ev.preventDefault();
        this.close();
      }
    });
    for (const id of ["search-open", "search-open-phone", "search-open-notes", "search-open-documents", "search-open-sources"]) {
      $(id)?.addEventListener("click", () => this.open());
    }
    $("search-close")?.addEventListener("click", () => this.close());
    this.wireFilters();
    this.input.addEventListener("input", () => this.typed());
    this.view.addEventListener("keydown", (ev) => this.keys(ev));
    this.results.addEventListener("click", (ev) => {
      const row = ev.target.closest("button[data-i]");
      if (row) {
        this.pick(Number(row.dataset.i));
      }
    });
  }

  wireFilters() {
    const pills = [...document.querySelectorAll("#search-filters .filter-pill")];
    for (const pill of pills) {
      pill.addEventListener("click", () => {
        this.kind = pill.dataset.searchKind || "all";
        for (const p of pills) {
          p.setAttribute("aria-pressed", String(p === pill));
        }
        this.renderHits();
      });
    }
  }

  notice(text) {
    const n = $("search-notice");
    if (!n) {
      return;
    }
    n.textContent = text || "";
    n.hidden = !text;
  }

  cancelPending() {
    clearTimeout(this.timer);
    this.timer = null;
    this.abort?.abort();
    this.abort = null;
  }

  open() {
    this.active = true;
    this.notice("");
    this.onOpenView?.();
    this.input.select();
    this.input.focus();
  }

  deactivate() {
    this.active = false;
    this.cancelPending();
    this.notice("");
  }

  close() {
    if (!this.active && $("app")?.dataset.section !== "search") {
      return;
    }
    this.deactivate();
    this.onCloseView?.();
  }

  typed() {
    this.notice("");
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.timer = null;
      this.run();
    }, DEBOUNCE_MS);
  }

  async run() {
    this.abort?.abort();
    const query = this.input.value.trim();
    if (!query) {
      this.show([], "");
      return;
    }
    const ac = new AbortController();
    this.abort = ac;
    try {
      const { hits } = await api.search(query, ac.signal);
      if (ac.signal.aborted || this.abort !== ac) {
        return;
      }
      this.show(hits, query);
    } catch (err) {
      if (err.name !== "AbortError" && !ac.signal.aborted && this.abort === ac) {
        this.message(err.message);
      }
    } finally {
      if (this.abort === ac) {
        this.abort = null;
      }
    }
  }

  message(text) {
    this.hits = [];
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = text;
    this.results.replaceChildren(p);
  }

  show(hits, query) {
    this.rawHits = hits;
    this.query = query;
    this.renderHits();
  }

  renderHits() {
    this.hits = [];
    if (!this.query) {
      if (this.count) {
        this.count.textContent = "";
      }
      this.message(t("search.empty_prompt", null, "Type to search your notes, chats, documents, and sources."));
      return;
    }
    const filtered = this.kind === "all" ? this.rawHits : this.rawHits.filter((h) => h.kind === this.kind);
    if (this.count) {
      this.count.textContent = filtered.length === 1
        ? t("search.results_one", null, "1 result")
        : t("search.results_other", { count: filtered.length }, `${filtered.length} results`);
    }
    if (filtered.length === 0) {
      this.message(t("search.no_results", { query: this.query }, `Nothing found for "${this.query}".`));
      return;
    }
    const re = highlighter(this.query);
    const nodes = [];
    for (const [kind, labelKey, fallback] of GROUPS) {
      const own = filtered.filter((h) => h.kind === kind);
      if (own.length === 0) {
        continue;
      }
      const head = document.createElement("h3");
      head.textContent = t(labelKey, null, fallback);
      const ul = document.createElement("ul");
      ul.className = "hits";
      for (const h of own) {
        ul.append(this.row(h, this.hits.push(h) - 1, re));
      }
      nodes.push(head, ul);
    }
    this.results.replaceChildren(...nodes);
  }

  row(h, i, re) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.className = "hit";
    b.dataset.i = String(i);
    const title = document.createElement("span");
    title.className = "hit-title";
    appendAll(title, marked(h.title || t("common.untitled", null, "Untitled"), re));
    if (h.loc && !h.title.endsWith(h.loc)) {
      const loc = document.createElement("span");
      loc.className = "hit-loc";
      loc.textContent = h.loc;
      title.append(loc);
    }
    const snip = document.createElement("span");
    snip.className = "hit-snip";
    appendAll(snip, marked(h.snippet, re));
    b.append(title, snip);
    li.append(b);
    return li;
  }

  keys(ev) {
    if (ev.defaultPrevented || isModalActive()) {
      return;
    }
    if (ev.key === "Escape") {
      ev.preventDefault();
      this.close();
      return;
    }
    const rows = [...this.results.querySelectorAll("button[data-i]")];
    const at = rows.indexOf(document.activeElement);
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      const next = at + (ev.key === "ArrowDown" ? 1 : -1);
      if (next >= 0 && next < rows.length) {
        rows[next].focus();
      } else if (next < 0) {
        this.input.focus();
      }
    } else if (ev.key === "Enter" && document.activeElement === this.input && this.hits?.length) {
      ev.preventDefault();
      clearTimeout(this.timer);
      this.pick(0);
    }
  }

  pick(i) {
    const hit = this.hits?.[i];
    if (!hit) {
      return;
    }
    this.cancelPending();
    this.notice("");
    try {
      Promise.resolve(this.go(hit)).catch((err) => {
        if ($("app")?.dataset.section === "search") {
          this.notice(err?.message || String(err));
        }
      });
    } catch (err) {
      if ($("app")?.dataset.section === "search") {
        this.notice(err?.message || String(err));
      }
    }
  }
}

function highlighter(query) {
  const words = query.match(/[^\s"]+/g) ?? [];
  const parts = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return parts.length ? new RegExp(`(${parts.join("|")})`, "giu") : null;
}

// marked returns text nodes and <mark> elements; the text is never parsed as markup.
function marked(text, re) {
  if (!re) {
    return [document.createTextNode(text)];
  }
  return text.split(re).map((part, i) => {
    if (i % 2 === 0) {
      return document.createTextNode(part);
    }
    const m = document.createElement("mark");
    m.textContent = part;
    return m;
  });
}
