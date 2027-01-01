// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Localizes stored and live inline chat tool-activity summaries from canonical English into the active UI locale.
import { t } from "./i18n.js";

const EXACT_KEYS = {
  "Skipped web search (not approved)": "tool.skipped_web_search",
  "Skipped web search (disabled)": "tool.skipped_web_search_disabled",
  "Web search is unavailable": "tool.web_search_unavailable",
  "Skipped fetching URL (not approved)": "tool.skipped_web_fetch",
  "Web fetch is unavailable": "tool.web_fetch_unavailable",
  "Read a source": "tool.read_source",
  "Checked todos (0 found)": "tool.checked_todos_empty",
  "Checked scheduled list (0 entries)": "tool.checked_schedule_empty",
  "Deleted a scheduled entry": "tool.deleted_schedule",
  "Skipped scheduling (not approved)": "tool.skipped_schedule",
  "Scheduling declined (approval unavailable)": "tool.declined_schedule",
  "Opened the calculator on the canvas": "tool.opened_calculator",
  "Removed a widget from the canvas": "tool.removed_canvas",
  "Stopped: too many calls": "tool.stopped_too_many_calls",
};

function countLabel(n, oneKey, otherKey) {
  return t(n === 1 ? oneKey : otherKey, { count: String(n) });
}

const RULES = [
  {
    re: /^Searched the web \((\d+) quer(?:y|ies), (\d+) results?\)$/,
    fmt: (m) => t("tool.searched_web", {
      queries: countLabel(Number(m[1]), "tool.query_one", "tool.query_other"),
      results: countLabel(Number(m[2]), "tool.result_one", "tool.result_other"),
    }),
  },
  { re: /^Searched the web for (.+)$/, fmt: (m) => t("tool.searched_web_for", { query: m[1] }) },
  { re: /^Web search failed: (.+)$/, fmt: (m) => t("tool.web_search_failed", { detail: m[1] }) },
  { re: /^Fetched (.+)$/, fmt: (m) => t("tool.fetched_host", { host: m[1] }) },
  { re: /^Fetching page failed: (.+)$/, fmt: (m) => t("tool.web_fetch_failed", { detail: m[1] }) },
  {
    re: /^Queried documents \((\d+) rows?\)$/,
    fmt: (m) => t("tool.queried_documents", { rows: countLabel(Number(m[1]), "tool.row_one", "tool.row_other") }),
  },
  { re: /^Looked through the sources, (\d+) found$/, fmt: (m) => t("tool.looked_sources", { count: m[1] }) },
  { re: /^Listed (\d+) todos \((.+)\)$/, fmt: (m) => t("tool.listed_todos", { count: m[1], view: m[2] }) },
  { re: /^Added todo "(.+)"$/, fmt: (m) => t("tool.added_todo", { title: m[1] }) },
  { re: /^Completed todo "(.+)"$/, fmt: (m) => t("tool.completed_todo", { title: m[1] }) },
  { re: /^Reopened todo "(.+)"$/, fmt: (m) => t("tool.reopened_todo", { title: m[1] }) },
  { re: /^Updated todo "(.+)"$/, fmt: (m) => t("tool.updated_todo", { title: m[1] }) },
  { re: /^Listed scheduled entries \((\d+)\)$/, fmt: (m) => t("tool.listed_schedule", { count: m[1] }) },
  { re: /^Scheduled (\d+) entries$/, fmt: (m) => t("tool.scheduled_entries", { count: m[1] }) },
  { re: /^Checked current time \((.+)\)$/, fmt: (m) => t("tool.checked_time", { detail: m[1] }) },
  { re: /^Added clock "(.+)" to the canvas$/, fmt: (m) => t("tool.added_clock", { title: m[1] }) },
  { re: /^Calculated (.+) = (.+)$/, fmt: (m) => t("tool.calculated", { expr: m[1], result: m[2] }) },
  { re: /^Looked at the canvas, (\d+) widgets$/, fmt: (m) => t("tool.looked_canvas", { count: m[1] }) },
  { re: /^Added (.+) "(.+)" to the canvas$/, fmt: (m) => t("tool.added_canvas", { kind: m[1], title: m[2] }) },
  { re: /^Changed "(.+)" on the canvas$/, fmt: (m) => t("tool.changed_canvas", { title: m[1] }) },
  { re: /^Inspected sheet "(.+)" of (.+)$/, fmt: (m) => t("tool.inspected_sheet", { sheet: m[1], file: m[2] }) },
  { re: /^Inspected spreadsheet (.+) \((\d+) sheets\)$/, fmt: (m) => t("tool.inspected_spreadsheet", { file: m[1], count: m[2] }) },
  { re: /^Updated chart "(.+)" \(v(\d+)\)$/, fmt: (m) => t("tool.updated_chart", { title: m[1], rev: m[2] }) },
  { re: /^Listed (\d+) pages$/, fmt: (m) => t("tool.listed_pages", { count: m[1] }) },
  { re: /^Searched for "(.+)", (\d+) pages$/, fmt: (m) => t("tool.searched_notes", { query: m[1], count: m[2] }) },
  { re: /^Read (.+)$/, fmt: (m) => t("tool.read_page", { path: m[1] }) },
  { re: /^Created (.+)$/, fmt: (m) => t("tool.created_page", { path: m[1] }) },
  { re: /^Wrote (.+)$/, fmt: (m) => t("tool.wrote_page", { path: m[1] }) },
  { re: /^Added to (.+)$/, fmt: (m) => t("tool.added_to_page", { path: m[1] }) },
  { re: /^Renamed (.+) to (.+)$/, fmt: (m) => t("tool.renamed_page", { from: m[1], to: m[2] }) },
  { re: /^Moved (.+) to (.+)$/, fmt: (m) => t("tool.moved_page", { from: m[1], to: m[2] }) },
  { re: /^Deleted (.+) \((\d+) pages\)$/, fmt: (m) => t("tool.deleted_pages", { path: m[1], count: m[2] }) },
  { re: /^Attached (.+) to (.+)$/, fmt: (m) => t("tool.attached_source", { name: m[1], path: m[2] }) },
];

// localizeToolSummary translates a canonical English tool summary string into the active UI locale.
export function localizeToolSummary(summary) {
  const raw = String(summary || "");
  const exactKey = EXACT_KEYS[raw];
  if (exactKey) {
    return t(exactKey);
  }
  for (const rule of RULES) {
    const match = rule.re.exec(raw);
    if (match) {
      return rule.fmt(match);
    }
  }
  return raw;
}

// splitRanSummary separates the bold action prefix from its trailing detail for inline tool-activity rows.
export function splitRanSummary(text) {
  const s = String(text || "");
  const colon = s.indexOf(": ");
  if (colon > 0) {
    return [s.slice(0, colon + 1), s.slice(colon + 1)];
  }
  const paren = s.indexOf(" (");
  if (paren > 0) {
    return [s.slice(0, paren), s.slice(paren)];
  }
  const space = s.indexOf(" ");
  if (space > 0) {
    return [s.slice(0, space), s.slice(space)];
  }
  return [s, ""];
}
