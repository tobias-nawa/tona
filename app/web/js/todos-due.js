// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The due label of a todo in the interface language. The server also sends an English due_label ("Today", "Jan 2");
// it is only the fallback for a todo without a parsable date.
import { formatDate, t } from "./i18n.js";

const DAY_MS = 86400000;

function localDay(d) {
  return Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
}

// Every label comes from due_date against the browser's own date, so Heute, Morgen, Gestern and the dates agree around
// midnight; the server's due_bucket counts days in UTC and is not used here. Dates are compared as days, not instants.
export function dueText(todo) {
  if (!todo.due_date) return todo.due_label || "";
  const due = Date.parse(`${todo.due_date}T00:00:00Z`);
  if (!Number.isFinite(due)) return todo.due_label || "";
  const days = Math.round((due - localDay(new Date())) / DAY_MS);
  if (days === 0) return t("todos.today");
  if (days === 1) return t("todos.tomorrow");
  if (days === -1) return t("todos.yesterday");
  const sameYear = new Date(due).getUTCFullYear() === new Date().getFullYear();
  const opts = { month: "short", day: "numeric", timeZone: "UTC", ...(sameYear ? {} : { year: "numeric" }) };
  return formatDate(new Date(due), opts);
}
