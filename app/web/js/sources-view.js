// Drawing for the Sources tab: list rows, the meta line and the "Used in" row. Text goes in with textContent only.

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

export function size(bytes) {
  if (bytes < 1024) {
    return `${bytes} bytes`;
  }
  if (bytes < 1024 * 1024) {
    return `${Math.round(bytes / 1024)} KB`;
  }
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

const KINDS = { uploaded: "uploaded", fetched: "fetched", web: "from web searches" };
export const kindName = (kind) => KINDS[kind] || kind;
const KIND_GROUP = { uploaded: "Uploaded", fetched: "Fetched", web: "Web" };

export function day(iso) {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

// row is one source in the list: the name in bold, size and origin under it, as in the design draft.
function row(src, selected, pick) {
  const b = el("button", src.id === selected ? "src on" : "src");
  b.type = "button";
  b.append(el("b", "", src.name), el("span", "", `${size(src.size)} · ${kindName(src.kind)}`));
  b.addEventListener("click", () => pick(src.id));
  return b;
}

// listNodes draws the sources; those about to be forgotten come first under their own heading.
export function listNodes(sources, selected, pick) {
  const soon = sources.filter((s) => s.forgotten_soon);
  const rest = sources.filter((s) => !s.forgotten_soon);
  const out = [];
  if (soon.length > 0) {
    out.push(el("h3", "grp", "Forgotten soon"), ...soon.map((s) => row(s, selected, pick)));
    if (rest.length > 0) {
      out.push(el("h3", "grp", "Everything else"));
    }
  }
  out.push(...rest.map((s) => row(s, selected, pick)));
  return out;
}

// facts are the grey spans under the title: size, pages, origin, date.
const TYPES = { pdf: "PDF", md: "Markdown", markdown: "Markdown", txt: "Text", jpg: "Image", jpeg: "Image", png: "Image" };

// typeName is the kind of file by its extension, for the first fact.
export function typeName(name) {
  const ext = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
  return TYPES[ext] || (ext ? ext.toUpperCase() : "File");
}

export function facts(src) {
  const parts = [`${typeName(src.name)}, ${size(src.size)}`];
  if (src.pages > 0) {
    parts.push(`${src.pages} pages`);
  }
  parts.push(src.origin, `added ${day(src.added)}`);
  parts.push(src.has_text ? "text version (.md)" : "text version comes later");
  return parts;
}

export function pathText(src) {
  return `Sources / ${KIND_GROUP[src.kind] || src.kind}`;
}

export function usedNodes(src) {
  if (src.used_in.length === 0) {
    return [el("span", "muted", "Not used yet.")];
  }
  return src.used_in.map((u) => el("span", "wl", `${u.kind === "chat" ? "Chat" : "Note"}: ${u.title || u.ref}`));
}
