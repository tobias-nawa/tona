// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DOM builders of the project memory page (#1642). Entries are user data: every text goes in through textContent.
import { getLocale, t } from "./i18n.js";

export const KINDS = ["rule", "decision", "fact", "dead_end"];

const GROUPS = {
  rule: ["memory.group_rules", "memory.group_rules_note"],
  decision: ["memory.group_decisions", "memory.group_decisions_note"],
  fact: ["memory.group_facts", "memory.group_facts_note"],
  dead_end: ["memory.group_dead_ends", "memory.group_dead_ends_note"],
};

export function el(tag, cls = "", text = "") {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text) node.textContent = text;
  return node;
}

const KIND_KEYS = {
  rule: "memory.kind_rule", decision: "memory.kind_decision", fact: "memory.kind_fact", dead_end: "memory.kind_dead_end",
};

export function kindName(kind) {
  return t(KIND_KEYS[kind] || KIND_KEYS.fact);
}

// shortDate writes "Dec 4", with the year when it is not this year. A date that cannot be read is shown as it came.
export function shortDate(raw) {
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return String(raw || "");
  const opts = { month: "short", day: "numeric" };
  if (d.getFullYear() !== new Date().getFullYear()) opts.year = "numeric";
  return new Intl.DateTimeFormat(getLocale(), opts).format(d);
}

function clip(text, n = 80) {
  return text.length > n ? `${text.slice(0, n)}...` : text;
}

function button(cls, label, action, id, aria = "") {
  const b = el("button", cls, label);
  b.type = "button";
  b.dataset.act = action;
  b.dataset.id = id;
  if (aria) b.setAttribute("aria-label", aria);
  return b;
}

function meta(entry) {
  const line = el("p", "mem-meta");
  const when = shortDate(entry.date);
  line.append(entry.source_session ? t("memory.from_chat", { date: when }) : t("memory.added_by_you", { date: when }));
  if (entry.replaced) {
    line.append(` ${t("memory.replaced")} `);
    line.append(el("s", "", entry.replaced));
  }
  return line;
}

// strengthTag says how an entry acts: a sure rule always, a noted entry only when it fits the request. The hint for a
// noted entry is a tooltip and, for a screen reader, hidden text.
function strengthTag(entry) {
  if (entry.strength === "noted") {
    const tag = el("span", "mem-tag", t("memory.noted"));
    tag.title = t("memory.noted_hint");
    tag.append(el("span", "sr", ` ${t("memory.noted_hint")}`));
    return tag;
  }
  return entry.kind === "rule" ? el("span", "mem-tag is-sure", t("memory.always")) : null;
}

// entryRow builds one entry. The row in edit mode holds an input in place of the text.
export function entryRow(entry, { editing = false } = {}) {
  const li = el("li", "mem-row");
  li.dataset.id = entry.id;
  const main = el("div", "mem-row-main");
  const acts = el("div", "mem-acts");
  if (editing) {
    const input = el("input", "mem-input mem-edit");
    input.type = "text";
    input.maxLength = 2000;
    input.value = entry.text;
    input.setAttribute("aria-label", t("memory.edit_field"));
    main.append(input);
    acts.append(button("send sm", t("memory.save"), "save", entry.id), button("quiet-btn", t("common.cancel"), "cancel", entry.id));
  } else {
    const tag = strengthTag(entry);
    const head = el("p", "mem-text", entry.text);
    main.append(head, meta(entry));
    if (tag) main.append(tag);
    const about = clip(entry.text);
    if (entry.strength === "noted") {
      acts.append(button("quiet-btn", t("memory.make_firm"), "firm", entry.id, t("memory.make_firm_aria", { text: about })));
    }
    acts.append(
      button("quiet-btn", t("memory.edit"), "edit", entry.id, t("memory.edit_aria", { text: about })),
      button("quiet-btn mem-del", t("common.delete"), "delete", entry.id, t("memory.delete_aria", { text: about })),
    );
  }
  li.append(main, acts);
  return li;
}

// newestFirst orders entries by date, the latest first; entries of one date keep the engine's order, the later first.
export function newestFirst(entries) {
  return entries
    .map((e, i) => [e, i, new Date(e.date).getTime() || 0])
    .sort((a, b) => b[2] - a[2] || b[1] - a[1])
    .map(([e]) => e);
}

// groupSections builds the four groups of entries, newest first; an empty group is left out.
export function groupSections(entries, editingID) {
  const out = [];
  for (const kind of KINDS) {
    const rows = newestFirst(entries.filter((e) => e.kind === kind));
    if (!rows.length) continue;
    const sec = el("section", "mem-group");
    const head = el("h3", "", t(GROUPS[kind][0]));
    head.id = `mem-g-${kind}`;
    sec.setAttribute("aria-labelledby", head.id);
    const list = el("ul", "mem-rows");
    for (const e of rows) list.append(entryRow(e, { editing: e.id === editingID }));
    sec.append(head, el("p", "muted small", t(GROUPS[kind][1])), list);
    out.push(sec);
  }
  return out;
}

// useRows builds the rows of "What a new chat starts with".
export function useRows(uses, byID) {
  const rows = [];
  for (const u of uses) {
    const e = byID.get(u.id);
    if (!e) continue;
    const li = el("li", "mem-use-row");
    li.append(el("span", "mem-use-text", e.text));
    const why = u.why === "always" ? t("memory.use_always", { kind: kindName(e.kind) }) : t("memory.use_match");
    li.append(el("span", "mem-use-why muted small", why));
    rows.push(li);
  }
  return rows;
}
