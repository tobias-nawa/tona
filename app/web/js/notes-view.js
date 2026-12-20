// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pieces of the notes screen that only build DOM nodes from data: the tree, the backlinks, the version list and the
// journal. All text goes in with textContent.
import { formatDateTime, t } from "./i18n.js";
import { lockIcon } from "./scope.js";

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) {
    node.className = cls;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function when(iso) {
  return formatDateTime(iso);
}

function moreRow(remaining, onMore) {
  const li = el("li", "tree-more");
  const btn = el("button", "ghost sm", t("common.show_more_count", { remaining }));
  btn.type = "button";
  btn.addEventListener("click", onMore);
  li.append(btn);
  return li;
}

// treeNodes builds the nested list of pages: a triangle for pages with child pages, then the name. ui is
// {current, collapsed (a Set of paths), open(path), toggle(path), treeLimit?, showMoreTree?}.
export function treeNodes(nodes, ui, budget = null) {
  const isRoot = !budget;
  const state = budget || { shown: 0, limit: ui.treeLimit || Infinity, skipped: 0 };
  const ul = el("ul", "tree");
  for (const n of nodes) {
    if (state.shown >= state.limit) {
      state.skipped += 1;
      continue;
    }
    state.shown += 1;
    const li = el("li");
    const row = el("div", n.path === ui.current ? "pg on" : "pg");
    const open = n.children.length > 0 && !ui.collapsed.has(n.path);
    row.append(triangle(n, open, ui));
    const button = el("button", n.virtual ? "pgname virtual" : "pgname", n.name);
    button.type = "button";
    button.title = n.path;
    if (n.path === ui.current) {
      button.setAttribute("aria-current", "true");
    }
    button.addEventListener("click", () => ui.open(n.path));
    row.append(button);
    if (n.scope === "local") {
      const ic = lockIcon(true, "ic ic-xs pg-lock");
      ic.setAttribute("aria-label", t("scope.note_only"));
      row.append(ic);
    }
    li.append(row);
    if (open) {
      li.append(treeNodes(n.children, ui, state));
    }
    ul.append(li);
  }
  if (isRoot && state.skipped > 0 && ui.showMoreTree) {
    ul.append(moreRow(state.skipped, ui.showMoreTree));
  }
  return ul;
}

function triangle(n, open, ui) {
  if (n.children.length === 0) {
    return el("span", "tw");
  }
  const btn = el("button", "tw", open ? "\u25be" : "\u25b8");
  btn.type = "button";
  btn.setAttribute("aria-expanded", String(open));
  btn.setAttribute("aria-label", t(open ? "notes.collapse_page" : "notes.expand_page", { name: n.name }));
  btn.addEventListener("click", () => ui.toggle(n.path));
  return btn;
}

// searchNodes lists the pages whose name or path contains the query, without regard to case, then the pages whose
// text matches (ui.bodyHits, [{path, snippet}] from the index) with the matching words under the name.
export function searchNodes(tree, query, ui) {
  const q = query.toLowerCase();
  const pages = flatten(tree);
  const byName = pages.filter((p) => p.path.toLowerCase().includes(q));
  const named = new Set(byName.map((p) => p.path));
  const known = new Map(pages.map((p) => [p.path, p]));
  const byText = (ui.bodyHits || [])
    .filter((h) => !named.has(h.path) && known.has(h.path))
    .map((h) => ({ ...known.get(h.path), snippet: h.snippet }));
  const matches = [...byName, ...byText];
  const limit = ui.searchLimit || Infinity;
  const ul = el("ul", "tree");
  for (const n of matches.slice(0, limit)) {
    const li = el("li");
    const row = el("div", n.path === ui.current ? "pg on" : "pg");
    row.append(el("span", "tw"));
    const button = el("button", "pgname", n.name);
    button.type = "button";
    button.title = n.path;
    button.addEventListener("click", () => ui.open(n.path));
    row.append(button);
    if (n.depth > 0) {
      row.append(el("span", "muted small", ` ${n.path.slice(0, n.path.length - n.name.length - 1).replaceAll("/", " / ")}`));
    }
    li.append(row);
    if (n.snippet) li.append(el("div", "muted small pg-snippet", n.snippet));
    ul.append(li);
  }
  if (matches.length > limit && ui.showMoreSearch) {
    ul.append(moreRow(matches.length - limit, ui.showMoreSearch));
  }
  return ul.children.length > 0 ? ul : el("p", "coming", t("notes.no_matches"));
}

// flatten lists every page of the tree as {path, name, depth}.
export function flatten(nodes, depth = 0) {
  return nodes.flatMap((n) => [{ path: n.path, name: n.name, depth }, ...flatten(n.children, depth + 1)]);
}

// pathLine writes a page path the way the page header shows it: Parent / Page.
export function pathLine(path) {
  return path.replaceAll("/", " / ");
}

// linkRow fills a row of page links; empty gives the text.
export function linkRow(box, paths, open, empty) {
  if (paths.length === 0) {
    box.replaceChildren(el("span", "muted", empty));
    return;
  }
  const name = (p) => p.slice(p.lastIndexOf("/") + 1);
  const names = paths.map(name);
  box.replaceChildren(...paths.map((p, i) => {
    // the name alone, the whole path when two links would read the same
    const button = el("button", "notelink", names.indexOf(names[i]) === names.lastIndexOf(names[i]) ? names[i] : pathLine(p));
    button.type = "button";
    button.title = p;
    button.addEventListener("click", () => open(p));
    return button;
  }));
}

// describe says in one line what a journal entry did.
export function describe(e) {
  const children = e.pages > 1
    ? t(e.pages - 1 === 1 ? "notes.journal_children_one" : "notes.journal_children_other", { count: e.pages - 1 })
    : "";
  switch (e.op) {
    case "create":
      return t("notes.journal_created", { path: e.path });
    case "save":
      return t("notes.journal_saved", { path: e.path });
    case "rename":
      return t("notes.journal_renamed", { path: e.path, to: e.to, children });
    case "move":
      return t("notes.journal_moved", { path: e.path, to: e.to, children });
    case "delete":
      return t("notes.journal_deleted", { path: e.path, children });
    default:
      return e.op;
  }
}

export function journalNodes(entries, actions) {
  if (entries.length === 0) {
    return [el("li", "muted", t("notes.journal_empty"))];
  }
  const latest = entries.findIndex((e) => !e.undone);
  return entries.map((e, i) => {
    const li = el("li", e.undone ? "vrow undone" : "vrow");
    li.append(el("span", "", `${when(e.time)}  ${describe(e)}${e.undone ? t("notes.journal_undone_suffix") : ""}`));
    if (i === latest) {
      const undo = el("button", "plain", t("common.undo"));
      undo.type = "button";
      undo.addEventListener("click", () => actions.undo());
      li.append(undo);
    } else if (e.op === "delete" && !e.undone) {
      const back = el("button", "plain", t("canvas.restore"));
      back.type = "button";
      back.addEventListener("click", () => actions.restore(e));
      li.append(back);
    }
    return li;
  });
}

// parentOptions fills a select with the pages a page may be put below; skip is a page whose subtree is left out.
export function parentOptions(select, tree, skip, selected) {
  const top = el("option", "", t("notes.top_level"));
  top.value = "";
  const options = [top];
  for (const n of flatten(tree)) {
    if (skip && (n.path === skip || n.path.startsWith(`${skip}/`))) {
      continue;
    }
    const o = el("option", "", `${"  ".repeat(n.depth)}${n.name}`);
    o.value = n.path;
    options.push(o);
  }
  select.replaceChildren(...options);
  select.value = selected || "";
}
