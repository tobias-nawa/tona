// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lightweight zero-dependency router and event bus for cross-panel navigation and domain refresh notifications.

const $ = (id) => document.getElementById(id);

export const PRIMARY_TABS = ["chats", "todos", "notes", "documents", "sources"];

function normalizeTarget(target) {
  if (typeof target === "string") {
    return { section: target };
  }
  return target && typeof target === "object" ? { ...target } : { section: "chats" };
}

export class AppBus {
  constructor() {
    this.handlers = new Map();
  }

  on(event, handler) {
    let set = this.handlers.get(event);
    if (!set) {
      set = new Set();
      this.handlers.set(event, set);
    }
    set.add(handler);
    return () => this.off(event, handler);
  }

  off(event, handler) {
    const set = this.handlers.get(event);
    if (!set) {
      return;
    }
    set.delete(handler);
    if (set.size === 0) {
      this.handlers.delete(event);
    }
  }

  emit(event, detail = null) {
    const set = this.handlers.get(event);
    if (!set) {
      return;
    }
    for (const handler of [...set]) {
      handler(detail);
    }
  }
}

export class AppRouter {
  constructor({ bus = new AppBus(), appEl = () => $("app"), tabs = PRIMARY_TABS, onBeforeTab, onAfterSection, beforeLeave } = {}) {
    this.bus = bus;
    this.appEl = appEl;
    this.tabs = tabs;
    this.onBeforeTab = onBeforeTab;
    this.onAfterSection = onAfterSection;
    this.beforeLeave = beforeLeave;
    this.sections = new Map();
    this.navListeners = new Set();
    this.navSeq = 0;
  }

  isNavCurrent(seq) {
    return seq === this.navSeq;
  }

  on(event, handler) {
    return this.bus.on(event, handler);
  }

  off(event, handler) {
    this.bus.off(event, handler);
  }

  emit(event, detail = null) {
    this.bus.emit(event, detail);
  }

  register(section, handler) {
    this.sections.set(section, handler);
    return () => {
      if (this.sections.get(section) === handler) {
        this.sections.delete(section);
      }
    };
  }

  onNavigate(handler) {
    this.navListeners.add(handler);
    return () => this.navListeners.delete(handler);
  }

  isTabVisible(name) {
    const el = $(`tab-${name}`);
    return Boolean(el && getComputedStyle(el).display !== "none");
  }

  syncTabIndexes(activeName) {
    const visible = this.tabs.filter((name) => this.isTabVisible(name));
    const focusTarget = visible.includes(activeName) ? activeName : (visible[0] || this.tabs[0]);
    for (const name of this.tabs) {
      const el = $(`tab-${name}`);
      if (!el) {
        continue;
      }
      el.setAttribute("aria-selected", String(name === activeName));
      el.tabIndex = name === focusTarget ? 0 : -1;
    }
  }

  setScreen(name, expectedSection = "") {
    const app = this.appEl();
    if (!app || (expectedSection && app.dataset.section !== expectedSection)) {
      return false;
    }
    app.dataset.screen = name;
    return true;
  }

  screenFor(section) {
    return (name) => this.setScreen(name, section);
  }

  setSection(name) {
    const app = this.appEl();
    if (app) {
      const prev = app.dataset.section || "";
      app.dataset.section = name;
      if (prev !== name) {
        this.bus.emit("section:change", { from: prev, to: name });
      }
    }
  }

  selectTab(name) {
    this.onBeforeTab?.(name);
    this.setSection(name);
    this.syncTabIndexes(name);
    this.onAfterSection?.(name);
  }

  pickTab(name) {
    this.selectTab(name);
    this.setScreen(name === "chats" ? "list" : name, name);
  }

  async navigate(rawTarget) {
    const target = normalizeTarget(rawTarget);
    if (this.beforeLeave && !(await this.beforeLeave(target, this.current().section))) {
      return undefined;
    }
    const seq = ++this.navSeq;
    const handler = this.sections.get(target.section);
    let result;
    if (handler) {
      result = await handler(target, seq);
    } else if (this.tabs.includes(target.section)) {
      this.pickTab(target.section);
    }
    if (seq !== this.navSeq) {
      return result;
    }
    for (const listener of [...this.navListeners]) {
      listener(target);
    }
    this.bus.emit("navigate", target);
    return result;
  }

  wireTabs() {
    window.matchMedia?.("(min-width: 761px)")?.addEventListener?.("change", () => {
      this.syncTabIndexes(this.appEl()?.dataset.section || "chats");
    });
    for (const name of this.tabs) {
      this.wireTabButton(name);
    }
  }

  wireTabButton(name) {
    const tab = $(`tab-${name}`);
    if (!tab) {
      return;
    }
    tab.addEventListener("click", () => this.navigate({ section: name }));
    tab.addEventListener("keydown", (ev) => this.onTabKeydown(ev, name));
  }

  onTabKeydown(ev, name) {
    const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 1, ArrowUp: -1 }[ev.key];
    if (!step) {
      return;
    }
    ev.preventDefault();
    const visible = this.tabs.filter((item) => this.isTabVisible(item));
    const idx = visible.indexOf(name);
    if (idx < 0 || visible.length === 0) {
      return;
    }
    const next = visible[(idx + step + visible.length) % visible.length];
    this.navigate({ section: next });
    $(`tab-${next}`)?.focus();
  }

  current() {
    const app = this.appEl();
    return {
      section: app?.dataset.section || "chats",
      screen: app?.dataset.screen || "chat",
    };
  }
}

export function createRouter(options = {}) {
  return new AppRouter(options);
}
