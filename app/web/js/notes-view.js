// Pieces of the notes screen that only build DOM nodes from data: the tree, the backlinks, the version list and the
// journal. All text goes in with textContent.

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

// treeNodes builds the nested list of pages; open(path) is called on a click.
export function treeNodes(nodes, current, open) {
  const ul = el("ul", "tree");
  for (const n of nodes) {
    const li = el("li");
    const button = el("button", n.virtual ? "item virtual" : "item", n.name);
    button.type = "button";
    button.title = n.path;
    if (n.path === current) {
      button.setAttribute("aria-current", "true");
    }
    button.addEventListener("click", () => open(n.path));
    li.append(button);
    if (n.children.length > 0) {
      li.append(treeNodes(n.children, current, open));
    }
    ul.append(li);
  }
  return ul;
}

// flatten lists every page of the tree as {path, depth}.
export function flatten(nodes, depth = 0) {
  return nodes.flatMap((n) => [{ path: n.path, name: n.name, depth }, ...flatten(n.children, depth + 1)]);
}

export function backlinkNodes(refs, open) {
  if (refs.length === 0) {
    return [el("li", "muted", "No page links here.")];
  }
  return refs.map((r) => {
    const li = el("li");
    const button = el("button", "notelink", r.path);
    button.type = "button";
    button.addEventListener("click", () => open(r.path));
    li.append(button);
    return li;
  });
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
