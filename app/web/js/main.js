// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Start: sign in with the token from the link, then mount panels onto the shared router and event bus.
import { api } from "./api.js";
import { AppLink } from "./app-link.js";
import { DictationController, insertAtCursor } from "./audio-dictate.js";
import { AudioTranscriptPanel } from "./audio-transcript.js";
import { BatchJobs } from "./batch-jobs.js";
import { Canvas } from "./canvas.js";
import { ChatView } from "./chat.js";
import { ModelSwitcher } from "./composer-models.js";
import { wireDialogs, wireGlobalKeys } from "./dialogs.js";
import { Documents } from "./documents.js";
import { EngineControl } from "./engine.js";
import { KnowledgeGraph } from "./graph.js";
import { initI18n, t } from "./i18n.js";
import { ChatList, displayTitle } from "./list.js";
import { Notes } from "./notes.js";
import { showOnboarding } from "./onboarding.js";
import { createRouter } from "./router.js";
import { Scheduled } from "./scheduled.js";
import { Search } from "./search.js";
import { showSignedOut, signIn, waitForApp } from "./signin.js";
import { SettingsPanels } from "./settings.js";
import { createProjectMemory } from "./memory-nav.js";
import { ShellChrome } from "./shell.js";
import { Sources } from "./sources.js";
import { announce, wireTabSync } from "./tab-sync.js";
import { initTheme } from "./theme.js";
import { ThinkingControl } from "./thinking-control.js";
import { Todos } from "./todos.js";
import { leaveGuard, warnOnUnload } from "./unsaved-guard.js";
import { UpdateBanner } from "./update-banner.js";
import { UrlRoute } from "./url-route.js";

const $ = (id) => document.getElementById(id);
const KIND_TO_SECTION = { note: "notes", chat: "chats", document: "documents", source: "sources", todo: "todos" };
const PAIRED_HIDDEN_NAV = [
  "scheduled-open", "knowledge-open", "memory-open", "scheduled-open-phone",
  "scheduled-open-notes", "scheduled-open-documents", "scheduled-open-sources",
];

let current = null; // id of the open chat, or null for a new one
let openSeq = 0; // monotonic sequence guarding async openChat transitions
let openAbort = null; // AbortController for the latest in-flight openChat fetch
let openIsReload = false; // true while a background reload of the current chat is in flight
let pairedDevice = false; // true when booted from a paired phone/LAN device session

function cancelPendingOpenChat() {
  if (!openAbort || openIsReload) return;
  openSeq += 1;
  openAbort.abort();
  openAbort = null;
}

const router = createRouter({
  onBeforeTab: (name) => {
    shell.closeChatMenu();
    if (name !== "chats") {
      cancelPendingOpenChat();
      shell.setCanvas(false);
    }
    batchJobs.setPaneVisible(false);
  },
  onAfterSection: () => shell.syncRail(),
  beforeLeave: (target, from) => leaveGuard(notes)(target, from),
});

const screen = (name, expectedSection = "") => router.setScreen(name, expectedSection);
const nav = (target) => router.navigate(target);
const emit = (event, detail) => router.emit(event, detail);

const shell = new ShellChrome({
  onOpenScheduled: () => nav({ section: "scheduled" }),
  onOpenSettings: () => nav({ section: "settings" }),
  onPhoneMenu: () => { cancelPendingOpenChat(); nav({ section: "chats" }); },
  onOpenCanvasSheet: () => canvas.draw(),
});

const list = new ChatList((id) => nav({ section: "chats", id }));
const notes = new Notes(router.screenFor("notes"), (file) => nav({ section: "audio", file }));
warnOnUnload(notes);
const canvas = new Canvas({
  onOpen: () => emit("canvas:open"),
  onCountChange: (n) => emit("canvas:count", n),
  onNoteInserted: async (path, openNow) => {
    if (openNow && path) {
      await nav({ section: "notes", id: path, reload: true });
    } else {
      emit("notes:changed");
    }
  },
});
const docs = new Documents(router.screenFor("documents"), async (chatId) => {
  try {
    const { chats } = await api.chats();
    list.set(chats);
    await nav({ section: "chats", id: chatId });
  } catch (err) {
    docs.notice(err?.message || t("error.load_chats"));
  }
});
const sources = new Sources(router.screenFor("sources"));
const todos = new Todos({
  openNote: (id) => nav({ section: "notes", id }),
  openDocument: (id) => nav({ section: "documents", id }),
  onNoteChanged: () => emit("notes:changed"),
});
const batchJobs = new BatchJobs({
  onStarted: () => emit("batch:started"),
});
const scheduled = new Scheduled({
  onOpenView: () => activateOverlay("scheduled", { keepBatch: scheduled.filter === "batch" }),
  onOpenNote: (id) => nav({ section: "notes", id }),
  onBack: () => router.pickTab("chats"),
  onShowBatch: (on) => emit("batch:pane", on),
  onDrawerOpen: (mode) => emit("batch:mode", mode),
});
const knowledge = new KnowledgeGraph({
  onOpenView: () => activateOverlay("knowledge"),
  onBack: () => router.pickTab("chats"),
  onOpenSourceItem: (src) => openKindTarget(src?.target_kind || src?.source_kind, src?.source_id),
});
createProjectMemory({ router, activate: activateOverlay });
const engine = new EngineControl(() => emit("engine:ready"));
const thinking = new ThinkingControl();
const view = new ChatView({
  ensureChat,
  canvas: {
    can: () => canvas.canJump(),
    jump: (target) => canvas.jump(target),
    changed: () => emit("canvas:changed"),
  },
  updated: (meta) => emit("chat:updated", meta),
  reload: (id) => (id === current ? openChat(id, true) : null),
  engineDown: () => emit("engine:refresh"),
  noteSaved: () => emit("notes:changed"),
  onStreaming: (on) => emit("engine:streaming", on),
  onNewChat: () => nav({ section: "chats", action: "new" }),
  onAudioFile: (file) => emit("audio:open", file),
  onWebSources: () => emit("sources:changed"),
  onWebSettings: () => emit("sources:web-settings"),
  openSource: (id) => nav({ section: "sources", id }),
  openDocument: (id, page = null) => nav({ section: "documents", id, page }),
  openNote: (id) => nav({ section: "notes", id }),
  onScheduleChanged: () => emit("scheduled:changed"),
  onTodoChanged: () => emit("todos:changed"),
  getThinkingEffort: () => thinking.value(),
});
const audioPanel = new AudioTranscriptPanel({
  onInsertChat: (text) => emit("chat:insert-text", text),
  onSavedNote: async (id) => {
    audioPanel.clear();
    await nav({ section: "notes", id, reload: true });
  },
  onError: (msg) => emit("chat:notice", msg),
});
new DictationController({
  button: $("mic-btn"),
  bar: $("rec-bar"),
  statusEl: $("rec-status"),
  stopBtn: $("rec-stop"),
  cancelBtn: $("rec-cancel"),
  target: $("input"),
  onError: (msg) => emit("chat:notice", msg),
});
const models = new ModelSwitcher({
  onSwitched: () => emit("engine:refresh"),
  onError: (msg) => emit("chat:notice", msg),
});
const updateBanner = new UpdateBanner();
const settingsPanels = new SettingsPanels();

const urlRoute = new UrlRoute({
  router,
  ids: { chats: () => current, notes: () => notes.page?.path, documents: () => docs.selected?.id, sources: () => sources.selected },
  close: { notes: async () => ((await notes.settle()) ? notes.clear() : null) },
});

function activateOverlay(section, { remember = false, keepCanvas = false, keepBatch = false } = {}) {
  cancelPendingOpenChat();
  if (remember) shell.rememberView();
  shell.closeChatMenu();
  if (!keepCanvas) shell.setCanvas(false);
  if (!keepBatch) batchJobs.setPaneVisible(false);
  router.setSection(section);
  screen(section);
  shell.syncRail();
  if (keepBatch) batchJobs.setPaneVisible(true);
}

function showTabContent(name) {
  if (name === "todos") return todos.show();
  if (name === "notes") return notes.show();
  if (name === "documents") return docs.show();
  if (name === "sources") return sources.show();
  return null;
}

function selectTabWithContent(name) {
  router.selectTab(name);
  showTabContent(name);
}

function restoreView() {
  shell.restoreView(selectTabWithContent, screen);
  if ($("app")?.dataset.section === "scheduled") {
    if (scheduled.filter === "batch") {
      batchJobs.setPaneVisible(true);
    } else if (scheduled.listDirty) {
      scheduled.renderList();
    }
  }
}

function openKindTarget(kind, id, page = null) {
  const section = KIND_TO_SECTION[kind];
  if (!section || !id) {
    return null;
  }
  return nav(page ? { section, id, page } : { section, id });
}

function registerRoutes() {
  router.register("chats", async ({ id, reload = false, action } = {}) => {
    if (action === "new") {
      newChat();
      return;
    }
    if (id) {
      await openChat(id, reload);
      return;
    }
    router.pickTab("chats");
  });
  router.register("todos", async ({ id } = {}) => {
    router.pickTab("todos");
    await (id ? todos.focusTodo(id) : todos.show());
  });
  router.register("notes", async ({ id, reload = false } = {}, seq) => {
    router.pickTab("notes");
    if (reload) {
      await notes.loadTree();
    } else {
      await notes.show();
    }
    if (id && router.isNavCurrent(seq) && $("app").dataset.section === "notes") {
      await notes.open(id);
    }
  });
  router.register("documents", async ({ id, page = null } = {}, seq) => {
    if (id) {
      docs.view = "all";
      docs.folder = "";
      docs.docType = "";
    }
    router.pickTab("documents");
    await docs.show();
    if (id && router.isNavCurrent(seq) && $("app").dataset.section === "documents") {
      await docs.open(id, true, page);
    }
  });
  router.register("sources", async ({ id } = {}, seq) => {
    router.pickTab("sources");
    await sources.show();
    if (id && router.isNavCurrent(seq) && $("app").dataset.section === "sources") {
      await sources.pick(id);
    }
  });
  router.register("scheduled", ({ id = "" } = {}) => scheduled.openView(id));
  router.register("knowledge", () => knowledge.openView());
  router.register("settings", () => {
    activateOverlay("settings", { remember: true, keepCanvas: true });
    if (!pairedDevice) {
      engine.refresh();
      sources.loadForget();
    }
    settingsPanels.load(pairedDevice);
  });
  router.register("audio", ({ file } = {}) => {
    router.selectTab("chats");
    screen("chat", "chats");
    audioPanel.openFile(file);
  });
}

function wireBusEvents() {
  router.on("notes:changed", () => (notes.loaded ? notes.afterModel() : null));
  router.on("todos:changed", () => (todos.loaded ? todos.refresh() : todos.refreshCount()));
  router.on("scheduled:changed", () => scheduled.refresh());
  router.on("sources:changed", () => sources.load());
  router.on("sources:web-settings", () => sources.loadWebAuto());
  router.on("canvas:open", () => shell.setCanvas(true));
  router.on("canvas:changed", () => {
    canvas.reload();
    shell.setCanvas(true);
  });
  router.on("canvas:count", (n) => {
    const el = $("canvas-toggle-count");
    if (el) el.textContent = n > 0 ? String(n) : "";
  });
  router.on("engine:refresh", () => engine.refresh());
  router.on("engine:ready", () => {
    if (view.noticeKind === "engine") view.notice("");
    models.refresh();
  });
  router.on("engine:streaming", (on) => engine.setStreaming(on));
  router.on("chat:updated", (meta) => {
    announce("/api/chats");
    list.upsert(meta);
    if (meta.id === current) {
      view.chatTitle = displayTitle(meta.title);
      $("chat-title").textContent = view.chatTitle;
      canvas.setTitle(view.chatTitle);
    }
  });
  router.on("chat:notice", (msg) => view.notice(msg));
  router.on("chat:insert-text", (text) => {
    insertAtCursor($("input"), text);
    view.grow();
  });
  router.on("audio:open", (file) => audioPanel.openFile(file));
  router.on("batch:pane", (on) => batchJobs.setPaneVisible(on));
  router.on("batch:mode", (mode) => batchJobs.setMode(mode));
  router.on("batch:started", () => {
    scheduled.closeDrawer();
    scheduled.setFilter("batch");
  });
}

async function ensureChat() {
  if (current) return current;
  const seq = ++openSeq;
  openAbort?.abort();
  const ac = new AbortController();
  openAbort = ac;
  openIsReload = false;
  try {
    const chat = await api.createChat();
    list.upsert(chat);
    if (seq !== openSeq) {
      return null;
    }
    const canvasState = await canvas.fetch(chat.id, ac.signal);
    if (seq !== openSeq) {
      return null;
    }
    current = chat.id;
    list.select(chat.id);
    view.show(chat, { preserveQueue: true });
    try {
      canvas.apply(chat.id, displayTitle(chat.title), canvasState);
    } catch (err) {
      canvas.notice(err?.message || String(err));
    }
    return chat.id;
  } catch (err) {
    if (seq !== openSeq || err?.name === "AbortError") return null;
    throw err;
  } finally {
    if (openAbort === ac) {
      openAbort = null;
      openIsReload = false;
    }
  }
}

const reportOpenChatError = (msg) => ($("app")?.dataset.section === "search" ? emit("search:notice", msg) : view.notice(msg));

async function openChat(id, isReload = false) {
  if (isReload && openAbort && !openIsReload) return;
  const seq = ++openSeq;
  openAbort?.abort();
  const ac = new AbortController();
  openAbort = ac;
  openIsReload = isReload;
  if (!isReload && id !== current) view.cancelForSwitch();
  try {
    const [chat, canvasState] = await Promise.all([api.chat(id, ac.signal), canvas.fetch(id, ac.signal)]);
    if (seq !== openSeq) return;
    current = id;
    list.select(id);
    view.show(chat);
    try {
      canvas.apply(id, displayTitle(chat.title), canvasState);
    } catch (err) {
      canvas.notice(err?.message || String(err));
    }
    if (!isReload) {
      router.selectTab("chats");
      screen("chat", "chats");
    }
  } catch (err) {
    if (seq !== openSeq || err?.name === "AbortError") return;
    reportOpenChatError(err.message);
  } finally {
    if (openAbort === ac) {
      openAbort = null;
      openIsReload = false;
    }
  }
}

function newChat() {
  openSeq += 1;
  openAbort?.abort();
  openAbort = null;
  openIsReload = false;
  view.cancelForSwitch();
  current = null;
  list.select(null);
  canvas.open(null, "");
  view.show(null);
  view.notice("");
  router.selectTab("chats");
  screen("chat", "chats");
  // After screen(): the composer measures its height here. Needed when already in a new chat (no switch).
  view.attach.clear();
  $("input").focus();
}

function wireNavigationChrome() {
  $("app").hidden = false;
  for (const id of ["search-open", "settings-open"]) $(id).hidden = false;
  if (pairedDevice) {
    for (const id of PAIRED_HIDDEN_NAV) {
      const node = $(id);
      if (node) node.hidden = true;
    }
    return;
  }
  for (const name of ["scheduled", "knowledge", "memory"]) {
    $(`${name}-open`).hidden = false;
    $(`${name}-open`).addEventListener("click", () => nav({ section: name }));
  }
}

async function start() {
  initTheme();
  const state = await signIn();
  if (state === "down") {
    waitForApp();
    return;
  }
  if (state !== "ok") {
    $("signin").hidden = false;
    return;
  }
  new AppLink({ banner: $("app-down-banner"), retry: $("app-down-retry"), onSignedOut: showSignedOut });
  const [i18nState, devInfo] = await Promise.all([
    initI18n(),
    api.devicesInfo().catch(() => null),
  ]);
  engine.paired = pairedDevice = Boolean(devInfo?.paired_device);
  // CSS hides every [data-desktop-only] control for a paired device; those controls call desktop-only routes (403).
  if (pairedDevice) document.documentElement.dataset.paired = "true";
  registerRoutes();
  wireBusEvents();
  wireTabSync({ api, list, docs, settings: settingsPanels, emit, paired: () => pairedDevice });
  wireNavigationChrome();
  router.wireTabs();
  new Search((hit) => openKindTarget(hit.kind, hit.src, hit.page || null), {
    onOpenView: () => activateOverlay("search", { remember: true, keepCanvas: true }),
    onCloseView: restoreView,
    router,
  });
  wireDialogs({
    api, view, list, shell,
    openSettings: () => nav({ section: "settings" }),
    newChat,
    getCurrent: () => current,
    onChatDeleted: (id) => docs.dropChat(id),
    restoreView,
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
  await urlRoute.start();
  if (chatsErr) view.notice(chatsErr);
  showOnboarding(i18nState, () => $("input")?.focus());
  if (!pairedDevice) {
    engine.refresh().then(() => {
      if (!models.loaded) models.refresh();
    });
    scheduled.start();
    updateBanner.check();
  } else {
    engine.refresh(); models.refresh();
  }
  todos.refreshCount();
}

start();
