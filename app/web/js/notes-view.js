// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pieces of the notes screen that only build DOM nodes from data: the tree, the backlinks, the version list and the
// journal. All text goes in with textContent.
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
  return new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}

// treeNodes builds the nested list of pages: a triangle for pages with child pages, then the name. ui is
// {current, collapsed (a Set of paths), open(path), toggle(path)}.
export function treeNodes(nodes, ui) {
  const ul = el("ul", "tree");
  for (const n of nodes) {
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
      ic.setAttribute("aria-label", "This note only");
      row.append(ic);
    }
    li.append(row);
    if (open) {
      li.append(treeNodes(n.children, ui));
    }
    ul.append(li);
  }
  return ul;
}

function triangle(n, open, ui) {
  if (n.children.length === 0) {
    return el("span", "tw");
  }
  const t = el("button", "tw", open ? "\u25be" : "\u25b8");
  t.type = "button";
  t.setAttribute("aria-expanded", String(open));
  t.setAttribute("aria-label", `${open ? "Collapse" : "Expand"} ${n.name}`);
  t.addEventListener("click", () => ui.toggle(n.path));
  return t;
}

// searchNodes lists the pages whose name or path contains the query, without regard to case.
export function searchNodes(tree, query, ui) {
  const q = query.toLowerCase();
  const ul = el("ul", "tree");
  for (const n of flatten(tree).filter((p) => p.path.toLowerCase().includes(q))) {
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
    ul.append(li);
  }
  return ul.children.length > 0 ? ul : el("p", "coming", "No page matches.");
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

export function versionNodes(versions, actions) {
  return versions.map((v, i) => {
    const li = el("li", "vrow");
    li.append(el("span", "", `${when(v.time)}, ${v.size} bytes${i === 0 ? ", newest" : ""}`));
    const view = el("button", "plain", "View");
    view.type = "button";
    view.addEventListener("click", () => actions.view(v));
    li.append(view);
    if (i > 0) {
      const restore = el("button", "plain", "Restore");
      restore.type = "button";
      restore.addEventListener("click", () => actions.restore(v));
      li.append(restore);
    }
    return li;
  });
}

// describe says in one line what a journal entry did.
export function describe(e) {
  const pages = e.pages > 1 ? ` with ${e.pages - 1} child pages` : "";
  switch (e.op) {
    case "create":
      return `Created ${e.path}`;
    case "save":
      return `Saved ${e.path}`;
    case "rename":
      return `Renamed ${e.path} to ${e.to}${pages}`;
    case "move":
      return `Moved ${e.path} to ${e.to}${pages}`;
    case "delete":
      return `Deleted ${e.path}${pages}`;
    default:
      return e.op;
  }
}

export function journalNodes(entries, actions) {
  if (entries.length === 0) {
    return [el("li", "muted", "Nothing yet.")];
  }
  const latest = entries.findIndex((e) => !e.undone);
  return entries.map((e, i) => {
    const li = el("li", e.undone ? "vrow undone" : "vrow");
    li.append(el("span", "", `${when(e.time)}  ${describe(e)}${e.undone ? " (undone)" : ""}`));
    if (i === latest) {
      const undo = el("button", "plain", "Undo");
      undo.type = "button";
      undo.addEventListener("click", () => actions.undo());
      li.append(undo);
    } else if (e.op === "delete" && !e.undone) {
      const back = el("button", "plain", "Restore");
      back.type = "button";
      back.addEventListener("click", () => actions.restore(e));
      li.append(back);
    }
    return li;
  });
}

// parentOptions fills a select with the pages a page may be put below; skip is a page whose subtree is left out.
export function parentOptions(select, tree, skip, selected) {
  const top = el("option", "", "Top level");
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
