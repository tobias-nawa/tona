// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Frontend XLIFF-backed localization runtime: loads /api/i18n, interpolates placeholders, updates DOM live (strict CSP).
import { api, setStatusErrorFormatter, setUnreachableFormatter } from "./api.js";
import { isPaired } from "./paired.js";

let activeLocale = "en";
let availableLocales = [{ code: "en", name: "English", nativeName: "English" }];
let catalog = Object.create(null);
let wiredSelect = false;
const listeners = new Set();
setStatusErrorFormatter((status) => t("error.server_status", { status }));
setUnreachableFormatter(() => t("error.app_unreachable", null, "tona-app is not running. This page reconnects when it is back."));

function interpolate(template, vars) {
  if (!vars) {
    return template;
  }
  return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (match, name) =>
    Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match,
  );
}

// t returns the translated string for key with optional {var} interpolation.
export function t(key, vars = null, fallback = "") {
  const raw = Object.prototype.hasOwnProperty.call(catalog, key) ? catalog[key] : fallback || key;
  return interpolate(raw, vars);
}

export function getLocale() {
  return activeLocale;
}

export function getLocales() {
  return availableLocales.slice();
}

export function onLocaleChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function notifyListeners() {
  for (const fn of listeners) {
    try {
      fn(activeLocale);
    } catch {
      // Keep remaining listeners running if one view fails to refresh.
    }
  }
}

// populateLocaleSelect fills a <select> with native locale labels using DOM nodes only (strict CSP).
export function populateLocaleSelect(selectEl, selectedCode = activeLocale) {
  if (!selectEl) {
    return;
  }
  const nodes = availableLocales.map((loc) => {
    const opt = document.createElement("option");
    opt.value = loc.code;
    opt.textContent = loc.nativeName || loc.name || loc.code;
    return opt;
  });
  selectEl.replaceChildren(...nodes);
  selectEl.value = selectedCode;
}

export function syncLocaleSelects() {
  for (const id of ["lang-select", "onboard-lang"]) {
    const el = document.getElementById(id);
    if (el) {
      populateLocaleSelect(el, activeLocale);
    }
  }
}

function applyAttr(root, selector, dataKey, setter) {
  for (const el of root.querySelectorAll(selector)) {
    const key = el.dataset[dataKey];
    if (key && Object.prototype.hasOwnProperty.call(catalog, key)) {
      setter(el, catalog[key]);
    }
  }
}

// applyTranslations updates all declarative data-i18n* attributes under root without touching innerHTML.
export function applyTranslations(root = document) {
  if (!root || !Object.keys(catalog).length) {
    return;
  }
  document.documentElement.lang = activeLocale;
  applyAttr(root, "[data-i18n]", "i18n", (el, val) => {
    el.textContent = val;
  });
  applyAttr(root, "[data-i18n-placeholder]", "i18nPlaceholder", (el, val) => {
    el.setAttribute("placeholder", val);
  });
  applyAttr(root, "[data-i18n-aria]", "i18nAria", (el, val) => {
    el.setAttribute("aria-label", val);
  });
  applyAttr(root, "[data-i18n-title]", "i18nTitle", (el, val) => {
    el.title = val;
  });
  applyAttr(root, "[data-i18n-alt]", "i18nAlt", (el, val) => {
    el.alt = val;
  });
  applyAttr(root, "[data-i18n-prompt]", "i18nPrompt", (el, val) => {
    el.dataset.prompt = val;
  });
}

function applyPayload(data) {
  if (!data || typeof data !== "object") {
    return;
  }
  if (Array.isArray(data.locales) && data.locales.length > 0) {
    availableLocales = data.locales;
  }
  if (data.locale) {
    activeLocale = data.locale;
  }
  if (data.strings && typeof data.strings === "object") {
    catalog = Object.assign(Object.create(null), data.strings);
  }
  applyTranslations(document);
  syncLocaleSelects();
  notifyListeners();
}

function wireSettingsSelect() {
  if (wiredSelect) {
    return;
  }
  const sel = document.getElementById("lang-select");
  if (!sel) {
    return;
  }
  wiredSelect = true;
  sel.addEventListener("change", () => {
    setLocale(sel.value).catch(() => {
      sel.value = activeLocale;
    });
  });
}

// initI18n loads the active locale catalog from GET /api/i18n (or URL ?locale= override) and applies it immediately.
export async function initI18n() {
  wireSettingsSelect();
  // A paired device cannot PATCH /api/settings, so its language choice lives in this browser (see setLocale).
  const urlLocale = new URLSearchParams(window.location.search).get("locale") || pairedLocale();
  try {
    const data = await api.i18n(urlLocale.trim());
    applyPayload(data);
    return data;
  } catch {
    syncLocaleSelects();
    return { locale: activeLocale, locales: availableLocales, onboarded: true, needs_onboarding: false };
  }
}

// previewLocale switches the UI live to code without persisting to settings.json (used during onboarding).
export async function previewLocale(code) {
  const data = await api.i18n(code);
  applyPayload(data);
  return data;
}

const PAIRED_LOCALE_KEY = "tona.paired-locale";

function pairedLocale() {
  try {
    return localStorage.getItem(PAIRED_LOCALE_KEY) || "";
  } catch {
    return "";
  }
}

// persistLocale stores the choice server-side on the desktop; a paired device keeps it in this browser because
// PATCH /api/settings is desktop-only.
export async function persistLocale(patch) {
  if (!isPaired()) {
    await api.updateSettings(patch);
    return;
  }
  if (patch.locale) {
    try {
      localStorage.setItem(PAIRED_LOCALE_KEY, patch.locale);
    } catch {
      // storage blocked: the language reverts on reload, which is acceptable
    }
  }
}

// setLocale switches the UI live and persists the choice (server on the desktop, localStorage when paired).
export async function setLocale(code) {
  const data = await api.i18n(code);
  await persistLocale({ locale: data.locale });
  applyPayload(data);
  return data;
}

function formatLocaleTag() {
  return activeLocale === "qps" ? "en" : activeLocale || "en";
}

// formatDateTime formats a Date or ISO timestamp using the active UI locale.
export function formatDateTime(value, opts = { dateStyle: "medium", timeStyle: "short" }) {
  const d = value instanceof Date ? value : new Date(value);
  if (!Number.isFinite(d.getTime())) {
    return "";
  }
  return d.toLocaleString(formatLocaleTag(), opts);
}

// formatDate formats a Date or ISO date string using the active UI locale.
export function formatDate(value, opts = { month: "short", day: "numeric", year: "numeric" }) {
  const d = value instanceof Date ? value : new Date(value);
  if (!Number.isFinite(d.getTime())) {
    return "";
  }
  return d.toLocaleDateString(formatLocaleTag(), opts);
}

// formatRelativeTime formats a Date or ISO timestamp using localized relative labels.
export function formatRelativeTime(value) {
  const ts = value instanceof Date ? value.getTime() : Date.parse(value);
  if (!Number.isFinite(ts)) {
    return "";
  }
  const diffMin = Math.floor((Date.now() - ts) / 60000);
  if (diffMin < 1) {
    return t("time.just_now");
  }
  if (diffMin < 60) {
    return t("time.minutes_ago", { count: diffMin });
  }
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) {
    return t("time.hours_ago", { count: diffHours });
  }
  return t("time.days_ago", { count: Math.floor(diffHours / 24) });
}
