// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Open tabs follow each other: a change that one tab makes (a chat, a page, a to-do, a document, a source, a setting) is
// announced on a BroadcastChannel, and the other tabs of the same address read it again. The message names only the area,
// never the text; a tab that reads again changes nothing, so no message answers another.

const AREAS = ["chats", "notes", "todos", "scheduled", "documents", "sources", "settings"];
const SETTLE_MS = 200; // a burst of changes is read once
const STALE_MS = 3000; // a tab that was hidden longer than this reads its area again when it is shown

// The channel exists only after followOtherTabs ran (the page, never a script that only imports the API client): an
// open channel keeps a Node process alive.
let channel = null;

// areaOf answers the area of an API path ("/api/notes/page" is "notes"), or "" for a path that no tab shows.
export function areaOf(path) {
  const m = /^\/api\/([a-z]+)(?:[/?]|$)/.exec(path);
  return m && AREAS.includes(m[1]) ? m[1] : "";
}

// announce tells the other tabs that a request changed the area of path.
export function announce(path) {
  const area = areaOf(path);
  if (area) channel?.postMessage({ area });
}

// followOtherTabs calls read[area]() in this tab when another tab changed that area, and the area of the open view when
// this tab comes back after a while. section() answers the open section.
export function followOtherTabs(read, section = () => "") {
  if (typeof BroadcastChannel !== "function") return;
  channel = new BroadcastChannel("tona-app-tabs");
  const timers = new Map();
  const later = (area) => {
    if (!read[area]) return;
    clearTimeout(timers.get(area));
    timers.set(area, setTimeout(() => read[area](), SETTLE_MS));
  };
  channel.addEventListener("message", (ev) => {
    const area = ev.data?.area;
    if (AREAS.includes(area)) later(area);
  });
  let hiddenAt = 0;
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") {
      hiddenAt = Date.now();
    } else if (hiddenAt && Date.now() - hiddenAt > STALE_MS) {
      hiddenAt = 0;
      later("chats");
      later(section());
    }
  });
}

// wireTabSync connects the areas to the panels of this tab; the open view is read only when it is that area.
export function wireTabSync({ api, list, docs, settings, emit, paired }) {
  const section = () => document.getElementById("app")?.dataset.section || "";
  const shown = (name) => section() === name;
  const typing = () => document.getElementById("view-settings")?.contains(document.activeElement);
  followOtherTabs({
    chats: () => api.chats().then(({ chats }) => list.set(chats)).catch(() => null),
    notes: () => emit("notes:changed"),
    todos: () => emit("todos:changed"),
    scheduled: () => emit("scheduled:changed"),
    sources: () => emit("sources:changed"),
    documents: () => (shown("documents") ? docs.refresh() : null),
    settings: () => (shown("settings") && !typing() ? settings.load(paired()) : null),
  }, section);
}
