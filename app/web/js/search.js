// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One search field for everything (Ctrl+K): notes and chats now, sources and code later. Hits show while typing, a few
// per group; Enter opens the first one. The server answers from its index, so a hit is never older than the last save.
import { api } from "./api.js";
import { isApplePlatform } from "./chat-actions.js";

const $ = (id) => document.getElementById(id);
const GROUPS = [
  ["note", "Notes"],
  ["chat", "Chats"],
  ["document", "Documents"],
  ["source", "Sources"],
  ["code", "Code"],
];
const DEBOUNCE_MS = 150;

export class Search {
  // go(hit) opens the hit in its own area.
  constructor(go) {
    this.go = go;
    this.timer = null;
    this.abort = null;
    this.dialog = $("search-dialog");
    this.input = $("search-input");
    this.results = $("search-results");
    this.wire();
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
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        this.open();
      }
    });
    for (const id of ["search-open", "search-open-phone", "search-open-notes", "search-open-documents", "search-open-sources"]) {
      $(id).addEventListener("click", () => this.open());
    }
    $("search-close").addEventListener("click", () => this.dialog.close());
    this.input.addEventListener("input", () => this.typed());
    this.dialog.addEventListener("keydown", (ev) => this.keys(ev));
    this.dialog.addEventListener("close", () => this.abort?.abort());
    this.results.addEventListener("click", (ev) => {
      const row = ev.target.closest("button[data-i]");
      if (row) {
        this.pick(Number(row.dataset.i));
      }
    });
  }

  open() {
    if (!this.dialog.open) {
      this.dialog.showModal();
    }
    this.input.select();
    this.input.focus();
  }

  typed() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.run(), DEBOUNCE_MS);
  }

  async run() {
    this.abort?.abort();
    const query = this.input.value.trim();
    if (!query) {
      this.show([], "");
      return;
    }
    this.abort = new AbortController();
    try {
      const { hits } = await api.search(query, this.abort.signal);
      this.show(hits, query);
    } catch (err) {
      if (err.name !== "AbortError") {
        this.message(err.message);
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
    this.hits = [];
    if (!query) {
      this.message("Type to search your notes, chats, and documents.");
      return;
    }
    if (hits.length === 0) {
      this.message(`Nothing found for "${query}".`);
      return;
    }
    const re = highlighter(query);
    const nodes = [];
    for (const [kind, label] of GROUPS) {
      const own = hits.filter((h) => h.kind === kind);
      if (own.length === 0) {
        continue;
      }
      const head = document.createElement("h3");
      head.textContent = label;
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
    title.append(...marked(h.title || "Untitled", re));
    if (h.loc && !h.title.endsWith(h.loc)) {
      const loc = document.createElement("span");
      loc.className = "hit-loc";
      loc.textContent = h.loc;
      title.append(loc);
    }
    const snip = document.createElement("span");
    snip.className = "hit-snip";
    snip.append(...marked(h.snippet, re));
    b.append(title, snip);
    li.append(b);
    return li;
  }

  keys(ev) {
    if (ev.key === "Escape") {
      // One Escape closes, as in every command palette; the search field would first clear its text instead
      ev.preventDefault();
      this.dialog.close();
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
    if (hit) {
      this.dialog.close();
      this.go(hit);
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
