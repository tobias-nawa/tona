// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Start: sign in with the token from the link, then wire the panels, the chat and the dialogs.
import { api } from "./api.js";
import { DictationController, insertAtCursor } from "./audio-dictate.js";
import { AudioTranscriptPanel } from "./audio-transcript.js";
import { BatchJobs } from "./batch-jobs.js";
import { Canvas } from "./canvas.js";
import { ChatView } from "./chat.js";
import { ModelSwitcher } from "./composer-models.js";
import { wireDialogs, wireGlobalKeys } from "./dialogs.js";
import { ChatList } from "./list.js";
import { Documents } from "./documents.js";
import { EngineControl } from "./engine.js";
import { KnowledgeGraph } from "./graph.js";
import { Notes } from "./notes.js";
import { Scheduled } from "./scheduled.js";
import { Search } from "./search.js";
import { ShellChrome } from "./shell.js";
import { Sources } from "./sources.js";
import { initTheme } from "./theme.js";
import { initI18n, t } from "./i18n.js";
import { showOnboarding } from "./onboarding.js";
import { ThinkingControl } from "./thinking-control.js";
import { Todos } from "./todos.js";
import { SettingsPanels } from "./settings.js";
import { UpdateBanner } from "./update-banner.js";

const $ = (id) => document.getElementById(id);

let current = null; // id of the open chat, or null for a new one
const list = new ChatList(open);
let audioPanel = null;
const notes = new Notes(screen, (file) => {
  if (selectTab) {
    selectTab("chats");
  }
  screen("chat");
  audioPanel?.openFile(file);
});
const canvas = new Canvas({
  onOpen: () => shell.setCanvas(true),
  onCountChange: (n) => {
    const el = $("canvas-toggle-count");
    if (el) {
      el.textContent = n > 0 ? String(n) : "";
    }
  },
  onNoteInserted: async (path, openNow) => {
    if (notes.loaded) {
      await notes.loadTree();
    }
    if (openNow && path) {
      if (pickSection) {
        pickSection("notes");
      }
      await notes.show();
      await notes.open(path);
    }
  },
});
const docs = new Documents(screen, async (chatId) => {
  const { chats } = await api.chats();
  list.set(chats);
  await open(chatId);
});
const sources = new Sources(screen);
let selectTab = null;
let pickSection = null;
const todos = new Todos({
  openNote: async (path) => {
    if (pickSection) pickSection("notes");
    await notes.show();
    await notes.open(path);
  },
  openDocument: async (id) => {
    docs.view = "all";
    docs.docType = "";
    if (pickSection) pickSection("documents");
    await docs.show();
    await docs.open(id, true);
  },
  onNoteChanged: () => (notes.loaded ? notes.loadTree() : null),
});
const shell = new ShellChrome({
  onOpenScheduled: () => scheduled.openView(""),
  onOpenSettings: () => openSettings(),
  onPhoneMenu: () => screen("list"),
  onOpenCanvasSheet: () => canvas.draw(),
});
const scheduled = new Scheduled({
  onOpenView: () => {
    shell.closeChatMenu();
    shell.setCanvas(false);
    $("app").dataset.section = "scheduled";
    screen("scheduled");
    shell.syncRail();
    if (scheduled.filter === "batch") {
      batchJobs.setPaneVisible(true);
    }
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
  onShowBatch: (on) => batchJobs.setPaneVisible(on),
  onDrawerOpen: (mode) => batchJobs.setMode(mode),
});
const batchJobs = new BatchJobs({
  onStarted: () => {
    scheduled.closeDrawer();
    scheduled.setFilter("batch");
  },
});
const knowledge = new KnowledgeGraph({
  onOpenView: () => {
    shell.closeChatMenu();
    shell.setCanvas(false);
    batchJobs.setPaneVisible(false);
    $("app").dataset.section = "knowledge";
    screen("knowledge");
    shell.syncRail();
  },
  onBack: () => {
    if (pickSection) {
      pickSection("chats");
    }
    screen("list");
  },
  onOpenSourceItem: async (src) => {
    if (!src || !src.source_id) {
      return;
    }
    const target = src.target_kind || src.source_kind;
    if (target === "note") {
      if (pickSection) {
        pickSection("notes");
      }
      await notes.show();
      await notes.open(src.source_id);
    } else if (target === "document") {
      docs.view = "all";
      docs.docType = "";
      if (pickSection) {
        pickSection("documents");
      }
      await docs.show();
      await docs.open(src.source_id, true);
    } else if (target === "chat") {
      if (pickSection) {
        pickSection("chats");
      }
      await open(src.source_id);
    } else if (target === "source") {
      if (pickSection) {
        pickSection("sources");
      }
      await sources.show();
      await sources.pick(src.source_id);
    }
  },
});
const engine = new EngineControl(() => {
  if (view.noticeKind === "engine") {
    view.notice("");
  }
  models.refresh();
});
const view = new ChatView({
  ensureChat,
  canvas: {
    can: () => canvas.canJump(),
    jump: (t) => canvas.jump(t),
    changed: () => {
      canvas.reload();
      shell.setCanvas(true);
    },
  },
  updated: (meta) => {
    list.upsert(meta);
    view.chatTitle = meta.title;
    $("chat-title").textContent = meta.title;
    canvas.setTitle(meta.title);
  },
  reload: (id) => (id === current ? open(id, true) : null),
  engineDown: () => checkEngine(),
  noteSaved: () => (notes.loaded ? notes.loadTree() : null),
  onStreaming: (on) => engine.setStreaming(on),
  onNewChat: () => newChat(),
  onAudioFile: (file) => audioPanel?.openFile(file),
  onWebSources: () => sources.load(),
  onWebSettings: () => sources.loadWebAuto(),
  openSource: async (id) => {
    if (pickSection) {
      pickSection("sources");
    }
    await sources.show();
    await sources.pick(id);
  },
  openDocument: async (id, page = null) => {
    docs.view = "all";
    docs.folder = "";
    docs.docType = "";
    if (pickSection) {
      pickSection("documents");
    }
    await docs.show();
    await docs.open(id, true, page);
  },
  openNote: async (path) => {
    if (pickSection) {
      pickSection("notes");
    }
    await notes.show();
    await notes.open(path);
  },
  onScheduleChanged: () => scheduled.refresh(),
  onTodoChanged: () => (todos.loaded ? todos.refresh() : todos.refreshCount()),
  getThinkingEffort: () => thinking.value(),
});
audioPanel = new AudioTranscriptPanel({
  onInsertChat: (text) => {
    insertAtCursor($("input"), text);
    view.grow();
  },
  onSavedNote: async (path) => {
    audioPanel.clear();
    if (pickSection) {
      pickSection("notes");
    }
    await notes.loadTree();
    await notes.open(path);
  },
  onError: (msg) => view.notice(msg),
});
new DictationController({
  button: $("mic-btn"),
  bar: $("rec-bar"),
  statusEl: $("rec-status"),
  stopBtn: $("rec-stop"),
  cancelBtn: $("rec-cancel"),
  target: $("input"),
  onError: (msg) => view.notice(msg),
});
const models = new ModelSwitcher({
  onSwitched: () => checkEngine(),
  onError: (msg) => view.notice(msg),
});
const thinking = new ThinkingControl();
const updateBanner = new UpdateBanner();
const settingsPanels = new SettingsPanels();

// signIn sends the token of the link once and removes it from the address bar and the history entry.
async function signIn() {
  const token = new URLSearchParams(location.hash.slice(1)).get("token");
  if (token) {
    history.replaceState(null, "", "/" + location.search);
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
  await canvas.open(chat.id, chat.title);
  return chat.id;
}

// screen picks what a phone shows (chat, list, notes, sources); the desktop shows everything at once.
function screen(name) {
  $("app").dataset.screen = name;
}

async function open(id, isReload = false) {
  if (!isReload && id !== current) {
    view.cancelForSwitch();
  }
  try {
    const chat = await api.chat(id);
    current = id;
    list.select(id);
    await canvas.open(id, chat.title);
    view.show(chat);
    if (selectTab) {
      selectTab("chats");
    } else {
      $("app").dataset.section = "chats";
    }
    screen("chat");
  } catch (err) {
    view.notice(err.message);
  }
}

function newChat() {
  view.cancelForSwitch();
  current = null;
  list.select(null);
  canvas.open(null, "");
  view.show(null);
  view.notice("");
  if (selectTab) {
    selectTab("chats");
  } else {
    $("app").dataset.section = "chats";
  }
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
  } else if (hit.kind === "document") {
    pick("documents");
    await docs.show();
    await docs.open(hit.src, true);
  } else if (hit.kind === "source") {
    pick("sources");
    await sources.show();
    await sources.pick(hit.src);
  }
}

function tabs() {
  const all = ["chats", "todos", "notes", "documents", "sources"];
  const isTabVisible = (name) => {
    const el = $(`tab-${name}`);
    return Boolean(el && getComputedStyle(el).display !== "none");
  };
  const syncTabIndexes = (activeName) => {
    const visible = all.filter(isTabVisible);
    const focusTarget = visible.includes(activeName) ? activeName : (visible[0] || all[0]);
    for (const name of all) {
      const el = $(`tab-${name}`);
      el.setAttribute("aria-selected", String(name === activeName));
      el.tabIndex = name === focusTarget ? 0 : -1;
    }
  };
  const setTab = (name) => {
    shell.closeChatMenu();
    if (name !== "chats") {
      shell.setCanvas(false);
    }
    batchJobs.setPaneVisible(false);
    $("app").dataset.section = name;
    if (name === "todos") {
      todos.show();
    } else if (name === "notes") {
      notes.show();
    } else if (name === "documents") {
      docs.show();
    } else if (name === "sources") {
      sources.show();
    }
    syncTabIndexes(name);
    shell.syncRail();
  };
  const pick = (name) => {
    setTab(name);
    screen(name === "chats" ? "list" : name);
  };
  selectTab = setTab;
  pickSection = pick;
  window.matchMedia?.("(min-width: 761px)")?.addEventListener?.("change", () => {
    syncTabIndexes($("app").dataset.section || "chats");
  });
  new Search((hit) => openHit(hit, pick), {
    onOpenView: () => {
      shell.rememberView();
      shell.closeChatMenu();
      batchJobs.setPaneVisible(false);
      $("app").dataset.section = "search";
      screen("search");
      shell.syncRail();
    },
    onCloseView: () => shell.restoreView(selectTab, screen),
  });
  all.forEach((t) => {
    const tab = $(`tab-${t}`);
    tab.addEventListener("click", () => pick(t));
    tab.addEventListener("keydown", (ev) => {
      const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 1, ArrowUp: -1 }[ev.key];
      if (!step) {
        return;
      }
      ev.preventDefault();
      const visible = all.filter(isTabVisible);
      const idx = visible.indexOf(t);
      if (idx < 0 || visible.length === 0) {
        return;
      }
      const next = visible[(idx + step + visible.length) % visible.length];
      pick(next);
      $(`tab-${next}`).focus();
    });
  });
}

function openSettings() {
  shell.rememberView();
  shell.closeChatMenu();
  batchJobs.setPaneVisible(false);
  $("app").dataset.section = "settings";
  screen("settings");
  shell.syncRail();
  checkEngine();
  sources.loadForget();
  settingsPanels.load();
}

async function start() {
  initTheme();
  if (!(await signIn())) {
    $("signin").hidden = false;
    return;
  }
  const i18nState = await initI18n();
  $("app").hidden = false;
  $("scheduled-open").hidden = false;
  $("knowledge-open").hidden = false;
  $("search-open").hidden = false;
  $("settings-open").hidden = false;
  $("scheduled-open").addEventListener("click", () => scheduled.openView(""));
  $("knowledge-open").addEventListener("click", () => knowledge.openView());
  tabs();
  wireDialogs({
    api, view, list, shell, openSettings, newChat,
    getCurrent: () => current,
    restoreView: () => shell.restoreView(selectTab, screen),
  });
  $("new-chat").addEventListener("click", newChat);
  wireGlobalKeys(view, newChat);
  let chatsErr = "";
  try {
    const { chats } = await api.chats();
    list.set(chats);
  } catch (err) {
    chatsErr = err?.message || t("error.load_chats");
  }
  newChat();
  if (chatsErr) {
    view.notice(chatsErr);
  }
  showOnboarding(i18nState, () => $("input")?.focus());
  checkEngine().then(() => {
    if (!models.loaded) {
      models.refresh();
    }
  });
  scheduled.start();
  todos.refreshCount();
  updateBanner.check();
}

start();
