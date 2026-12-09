// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Theme switcher (System / Light / Dark) persisted under localStorage key "tona_theme".

const KEY = "tona_theme";
const MODES = ["system", "light", "dark"];

function readPref() {
  try {
    const v = localStorage.getItem(KEY);
    return MODES.includes(v) ? v : "system";
  } catch {
    return "system";
  }
}

function savePref(mode) {
  try {
    localStorage.setItem(KEY, mode);
  } catch {
    // Ignore storage errors in restricted contexts.
  }
}

function applyTheme(mode) {
  const root = document.documentElement;
  if (mode === "light" || mode === "dark") {
    root.dataset.theme = mode;
  } else {
    delete root.dataset.theme;
  }
}

function syncButtons(buttons, mode) {
  for (const btn of buttons) {
    const on = btn.dataset.themeOpt === mode;
    btn.setAttribute("aria-checked", String(on));
    btn.tabIndex = on ? 0 : -1;
  }
}

export function initTheme() {
  const groups = [...document.querySelectorAll("[data-theme-seg], #theme-seg")];
  const uniqueGroups = [...new Set(groups)];
  const allButtons = uniqueGroups.flatMap((g) => [...g.querySelectorAll("[data-theme-opt]")]);
  let current = readPref();
  applyTheme(current);
  syncButtons(allButtons, current);

  const select = (mode) => {
    current = MODES.includes(mode) ? mode : "system";
    savePref(current);
    applyTheme(current);
    syncButtons(allButtons, current);
  };

  for (const seg of uniqueGroups) {
    const buttons = [...seg.querySelectorAll("[data-theme-opt]")];
    buttons.forEach((btn, i) => {
      btn.addEventListener("click", () => select(btn.dataset.themeOpt));
      btn.addEventListener("keydown", (ev) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key];
        if (!step) return;
        ev.preventDefault();
        const next = buttons[(i + step + buttons.length) % buttons.length];
        select(next.dataset.themeOpt);
        next.focus();
      });
    });
  }

  window.addEventListener("storage", (ev) => {
    if (ev.key === KEY) {
      current = readPref();
      applyTheme(current);
      syncButtons(allButtons, current);
    }
  });
}
