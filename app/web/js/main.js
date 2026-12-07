// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Start: sign in with the token from the link, then wire the panels, the chat and the dialogs.
import { api } from "./api.js";
import { ChatView } from "./chat.js";
import { ChatList } from "./list.js";
import { EngineControl } from "./engine.js";
import { Notes } from "./notes.js";
import { Scheduled } from "./scheduled.js";
import { Search } from "./search.js";

const $ = (id) => document.getElementById(id);

let current = null; // id of the open chat, or null for a new one
const list = new ChatList(open);
const notes = new Notes(screen);
let pickSection = null;
const scheduled = new Scheduled({
  onOpenView: () => {
    $("app").dataset.section = "scheduled";
    screen("scheduled");
  },
  onOpenNote: async (path) => {
    if (pickSection) {
      pickSection("notes");
    }
    await notes.show();
    await notes.open(path);
  },
  onBack: () => {
    if (pickSection) {
      pickSection("chats");
    }
    screen("list");
  },
});
const engine = new EngineControl(() => {
  if (view.noticeKind === "engine") {
    view.notice("");
  }
});
const view = new ChatView({
  ensureChat,
  updated: (meta) => {
    list.upsert(meta);
    $("chat-title").textContent = meta.title;
  },
  reload: (id) => (id === current ? open(id) : null),
  engineDown: () => checkEngine(),
});

// signIn sends the token of the link once and removes it from the address bar and the history entry.
async function signIn() {
  const token = new URLSearchParams(location.hash.slice(1)).get("token");
  if (token) {
    history.replaceState(null, "", "/");
    try {
      await api.signIn(token);
    } catch (err) {
      $("signin-text").textContent = err.message;
      return false;
    }
  }
  try {
    await api.session();
    return true;
  } catch {
    return false;
  }
}

async function ensureChat() {
  if (current) {
    return current;
  }
  const chat = await api.createChat();
  current = chat.id;
  list.upsert(chat);
  list.select(chat.id);
  view.show(chat);
  return chat.id;
}

// screen picks what a phone shows (chat, list, notes, sources); the desktop shows everything at once.
function screen(name) {
  $("app").dataset.screen = name;
}

async function open(id) {
  try {
    const chat = await api.chat(id);
    current = id;
    list.select(id);
    view.show(chat);
    $("app").dataset.section = "chats";
    screen("chat");
  } catch (err) {
    view.notice(err.message);
  }
}

function newChat() {
  current = null;
  list.select(null);
  view.show(null);
  view.notice("");
  $("app").dataset.section = "chats";
  screen("chat");
  $("input").focus();
}

function checkEngine() {
  return engine.refresh();
}

// openHit shows a search hit in its own area.
async function openHit(hit, pick) {
  if (hit.kind === "note") {
    pick("notes");
    await notes.show();
    await notes.open(hit.src);
  } else if (hit.kind === "chat") {
    pick("chats");
    await open(hit.src);
  }
}

function tabs() {
  const all = ["chats", "notes", "sources"];
  const pick = (name) => {
    screen(name === "chats" ? "list" : name);
    $("app").dataset.section = name;
    if (name === "notes") {
      notes.show();
    }
    for (const t of all) {
      const on = t === name;
      $(`tab-${t}`).setAttribute("aria-selected", String(on));
      $(`tab-${t}`).tabIndex = on ? 0 : -1;
      $(`panel-${t}`).hidden = !on;
    }
  };
  pickSection = pick;
  new Search((hit) => openHit(hit, pick));
  all.forEach((t, i) => {
    const tab = $(`tab-${t}`);
    tab.addEventListener("click", () => pick(t));
    tab.addEventListener("keydown", (ev) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
      if (step) {
        const next = all[(i + step + all.length) % all.length];
        pick(next);
        $(`tab-${next}`).focus();
      }
    });
  });
}

function openSettings() {
  checkEngine();
  $("settings").showModal();
}

// phone adds the controls of the phone layout: back to the list, the canvas and chat options as sheets.
function phone() {
  $("back").addEventListener("click", () => screen("list"));
  $("scheduled-open-phone").addEventListener("click", () => scheduled.openView(""));
  $("scheduled-open-notes").addEventListener("click", () => scheduled.openView(""));
  $("settings-open-phone").addEventListener("click", openSettings);
  $("settings-open-notes").addEventListener("click", openSettings);
  $("settings-open-sources").addEventListener("click", openSettings);
  $("canvas-open").addEventListener("click", () => $("canvas-sheet").showModal());
  $("more").addEventListener("click", () => $("chat-sheet").showModal());
  $("sheet-rename").addEventListener("click", () => {
    $("chat-sheet").close();
    $("rename").click();
  });
  $("sheet-delete").addEventListener("click", () => {
    $("chat-sheet").close();
    $("delete").click();
  });
  for (const button of document.querySelectorAll("dialog [data-close]")) {
    button.addEventListener("click", () => button.closest("dialog").close());
  }
}

function dialogs() {
  $("settings-open").addEventListener("click", openSettings);
  $("settings-close").addEventListener("click", () => $("settings").close());
  $("signout").addEventListener("click", async () => {
    await api.signOut().catch(() => null);
    location.reload();
  });
  $("rename").addEventListener("click", () => {
    $("rename-input").value = $("chat-title").textContent;
    $("rename-dialog").showModal();
  });
  $("rename-cancel").addEventListener("click", () => $("rename-dialog").close());
  $("rename-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    $("rename-dialog").close();
    try {
      view.cb.updated(await api.rename(current, $("rename-input").value));
    } catch (err) {
      view.notice(err.message);
    }
  });
  $("delete").addEventListener("click", () => $("delete-dialog").showModal());
  $("delete-cancel").addEventListener("click", () => $("delete-dialog").close());
  $("delete-confirm").addEventListener("click", async () => {
    $("delete-dialog").close();
    try {
      await api.remove(current);
      list.drop(current);
      newChat();
    } catch (err) {
      view.notice(err.message);
    }
  });
}

async function start() {
  if (!(await signIn())) {
    $("signin").hidden = false;
    return;
  }
  $("app").hidden = false;
  $("scheduled-open").hidden = false;
  $("search-open").hidden = false;
  $("settings-open").hidden = false;
  $("scheduled-open").addEventListener("click", () => scheduled.openView(""));
  tabs();
  dialogs();
  phone();
  $("new-chat").addEventListener("click", newChat);
  const { chats } = await api.chats();
  list.set(chats);
  newChat();
  checkEngine();
  scheduled.start();
}

start();
