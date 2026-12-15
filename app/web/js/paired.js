// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A paired phone browser may call only the scoped routes. main.js sets <html data-paired="true"> after
// GET /api/devices/info; CSS hides every [data-desktop-only] control, and code that would call a desktop-only route
// checks isPaired() first.
export function isPaired() {
  // Node behavior tests run modules with a minimal fake document that has no dataset.
  return document.documentElement?.dataset?.paired === "true";
}
