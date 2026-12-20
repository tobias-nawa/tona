// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The due label of a todo in the interface language. The server also sends an English due_label ("Today", "Jan 2");
// it is only the fallback for a todo without a date.
import { formatDate, t } from "./i18n.js";

const DAY_MS = 86400000;

function localDay(d) {
  return Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
}

export function dueText(todo) {
  if (!todo.due_date) return todo.due_label || "";
  if (todo.due_bucket === "today") return t("todos.today");
  if (todo.due_bucket === "tomorrow") return t("todos.tomorrow");
  const due = Date.parse(`${todo.due_date}T00:00:00Z`);
  if (!Number.isFinite(due)) return todo.due_label || "";
  const days = Math.round((due - localDay(new Date())) / DAY_MS);
  if (todo.due_bucket === "overdue" && days === -1) return t("todos.yesterday");
  const sameYear = new Date(due).getUTCFullYear() === new Date().getFullYear();
  const opts = { month: "short", day: "numeric", timeZone: "UTC", ...(sameYear ? {} : { year: "numeric" }) };
  return formatDate(new Date(due), opts);
}
