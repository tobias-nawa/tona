// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Apply the saved theme preference before first paint so dark mode never flashes white under strict CSP.
(() => {
  try {
    const pref = localStorage.getItem("tona_theme");
    if (pref === "light" || pref === "dark") {
      document.documentElement.dataset.theme = pref;
    } else {
      delete document.documentElement.dataset.theme;
    }
  } catch {
    // Storage unavailable; CSS prefers-color-scheme handles system mode.
  }
})();
