// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The address of a view: #/notes, #/notes/<page>, #/chat/<id>, #/documents/<id>, ... Every view the person reaches is a
// history entry, Back and Forward show the views again, and a reload or a link opens the view that the address names.
// The address follows the screen (the app state is the source of truth); a change of the address made by the person
// goes through the router like any click.

const WITH_ID = new Set(["notes", "documents", "sources"]);
const PLAIN = new Set(["todos", "scheduled", "knowledge", "memory", "settings"]);
const SETTLE_MS = 80; // a view that loads in two steps (the list, then the item) becomes one history entry

const isPhone = () => !window.matchMedia("(min-width: 761px)").matches;

// routeHash writes the hash of a view: section, screen, the id of the open item (null: none), and whether the screen
// is the phone's, which shows the list and the item one at a time (the list screen is named like the section).
export function routeHash(section, screen, id, phone = false) {
  if (section === "chats") {
    if (phone && screen === "list") return "#/chats";
    return id ? `#/chat/${encodeURIComponent(id)}` : "#/chat";
  }
  if (WITH_ID.has(section)) return id && !(phone && screen === section) ? `#/${section}/${encodeURIComponent(id)}` : `#/${section}`;
  return PLAIN.has(section) ? `#/${section}` : null;
}

// parseHash answers the router target of a hash, or null when the hash names no view.
export function parseHash(hash) {
  const m = /^#\/([a-z]+)(?:\/(.+))?$/.exec(hash);
  if (!m) return null;
  const [, name, rest] = m;
  let id = "";
  try {
    id = rest ? decodeURIComponent(rest) : "";
  } catch {
    return null;
  }
  if (name === "chat") return id ? { section: "chats", id } : { section: "chats", action: "new" };
  if (name === "chats") return { section: "chats" };
  if (WITH_ID.has(name)) return id ? { section: name, id } : { section: name };
  return PLAIN.has(name) && !id ? { section: name } : null;
}

export class UrlRoute {
  // ids maps a section to a function that answers the id of the item that is open in it. close maps a section to a
  // function that closes that item on a wide screen (false: refused); a section without one keeps its item, and the
  // address then names it.
  constructor({ router, ids, close = {}, app = () => document.getElementById("app") }) {
    this.router = router;
    this.ids = ids;
    this.close = close;
    this.app = app;
    this.timer = null;
    this.applying = 0;
  }

  // start opens the view of the address (if it names one), then follows the screen.
  async start() {
    const target = parseHash(location.hash);
    if (target) await this.router.navigate(target);
    this.sync(true);
    window.addEventListener("hashchange", () => this.fromAddress());
    new MutationObserver(() => this.later()).observe(this.app(), {
      attributes: true, subtree: true, attributeFilter: ["class", "data-section", "data-screen"],
    });
  }

  state() {
    const app = this.app();
    const section = app.dataset.section || "chats";
    const id = this.ids[section]?.() || "";
    return { section, id, hash: routeHash(section, app.dataset.screen || "", id, isPhone()) };
  }

  later() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.sync(false), SETTLE_MS);
  }

  // sync writes the address of the screen: a new history entry, or (replace) the current one.
  sync(replace) {
    const { hash } = this.state();
    if (this.applying > 0 || !hash || hash === location.hash) return;
    history[replace ? "replaceState" : "pushState"](null, "", hash);
  }

  async fromAddress() {
    const target = parseHash(location.hash);
    if (!target || location.hash === this.state().hash) return;
    this.applying += 1;
    try {
      await this.router.navigate(target);
    } finally {
      this.applying -= 1;
    }
    const now = this.state();
    if (!target.id && !target.action && now.section === target.section && now.id && !isPhone() && this.close[now.section]) {
      await this.close[now.section](); // the address names the view without an item: show it that way
    }
    this.sync(true); // whatever the screen shows is what the address names (a refused or reshaped navigation too)
  }
}
