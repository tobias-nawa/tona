// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Wires the project memory page (#1642) into the router: its section, and dropping the text of an undo when the page is left.
import { ProjectMemory } from "./memory.js";

export function createProjectMemory({ router, activate }) {
  const memory = new ProjectMemory({
    onOpenView: () => activate("memory"),
    onBack: () => router.pickTab("chats"),
  });
  router.register("memory", () => memory.openView());
  router.on("section:change", ({ from } = {}) => {
    if (from === "memory") memory.leave();
  });
  return memory;
}
