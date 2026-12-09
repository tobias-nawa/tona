// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure DOM editorial Entity Inspector and grounded Q&A thread renderer (#638).
import { KIND_LABELS, SOURCE_KIND_LABELS } from "./graph-layout.js";
import { t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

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

// renderEntityInspector populates the right-hand editorial Inspector for one selected entity.
export function renderEntityInspector(detail, { onSelectEntity, onOpenSource, messages }) {
  const ent = detail?.entity;
  if (!ent) {
    return;
  }
  $("kg-insp-kind").textContent = KIND_LABELS[ent.kind] || ent.kind || "Topic";
  $("kg-insp-title").textContent = ent.name || "";
  $("kg-insp-summary").textContent = ent.summary || t("knowledge.no_summary", null, "No summary available yet.");

  const pinBtn = $("kg-insp-pin");
  pinBtn.classList.toggle("is-pinned", Boolean(ent.pinned));
  pinBtn.setAttribute("aria-pressed", String(Boolean(ent.pinned)));
  const pinLabel = ent.pinned ? t("knowledge.unpin_topic", null, "Unpin topic") : t("knowledge.pin_topic", null, "Pin topic");
  pinBtn.title = pinLabel;
  pinBtn.setAttribute("aria-label", pinLabel);

  renderConnections(detail.connections || [], onSelectEntity);
  renderSources(detail.sources || [], onOpenSource);

  const input = $("kg-chat-input");
  input.placeholder = t("knowledge.ask_topic_named", { name: ent.name }, `Ask about ${ent.name}...`);
  renderChatThread($("kg-chat-thread"), messages || [], onOpenSource);
}

function renderConnections(conns, onSelectEntity) {
  const sec = $("kg-insp-rels-sec");
  const list = $("kg-insp-rels");
  list.replaceChildren();
  sec.hidden = conns.length === 0;
  for (const c of conns) {
    const btn = el("button", "kg-rel-row");
    btn.type = "button";
    btn.dataset.entityId = c.entity_id;
    btn.append(el("span", "kg-rel-verb", c.label || t("knowledge.related_to", null, "related to")), el("span", "kg-rel-target", c.name || ""));
    btn.addEventListener("click", () => onSelectEntity(c.entity_id));
    list.append(btn);
  }
}

function renderSources(srcs, onOpenSource) {
  const sec = $("kg-insp-sources-sec");
  const list = $("kg-insp-sources");
  list.replaceChildren();
  sec.hidden = srcs.length === 0;
  for (const s of srcs) {
    const btn = el("button", "kg-src-row");
    btn.type = "button";
    btn.dataset.sourceKind = s.source_kind;
    btn.dataset.sourceId = s.source_id;
    const typeLbl = SOURCE_KIND_LABELS[s.source_kind] || s.source_kind || "Source";
    btn.append(el("span", "kg-src-label", s.source_label || s.source_id), el("span", "kg-src-type", typeLbl));
    btn.addEventListener("click", () => onOpenSource(s));
    list.append(btn);
  }
}

// renderChatThread renders grounded Q&A turns with clickable source jump links.
export function renderChatThread(container, turns, onOpenSource) {
  container.replaceChildren();
  container.hidden = !turns || turns.length === 0;
  for (const turn of turns || []) {
    container.append(el("div", "kg-chat-q", turn.q));
    const ans = el("div", "kg-chat-a");
    ans.append(el("div", "", turn.a));
    if (turn.sources && turn.sources.length > 0 && onOpenSource) {
      const cites = el("div", "kg-chat-cites");
      for (const s of turn.sources.slice(0, 4)) {
        const b = el("button", "kg-chat-cite-btn", s.source_label || s.source_id);
        b.type = "button";
        b.addEventListener("click", () => onOpenSource(s));
        cites.append(b);
      }
      ans.append(cites);
    }
    container.append(ans);
  }
  if (turns && turns.length > 0) {
    container.scrollTop = container.scrollHeight;
  }
}
