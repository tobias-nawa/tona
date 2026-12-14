// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inline chat confirmation card when a coding agent holds the GPU (#67).
// Text is set with textContent only (strict CSP).
import { t } from "./i18n.js";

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

export function buildCodingGuardCard({ info = {}, onAnswer = () => {}, onCancel = () => {} }) {
  const li = el("li", "msg scheduler-card");
  li.setAttribute("role", "region");
  li.setAttribute("aria-label", t("scheduler.coding_active_aria"));

  const lead = el("p", "sc-text", t("scheduler.coding_active_text"));
  li.append(lead);

  const details = [];
  if (info.coding_project) {
    details.push(t("scheduler.project", { name: info.coding_project }));
  }
  if (info.coding_model) {
    details.push(t("scheduler.model", { name: info.coding_model }));
  }
  if (details.length > 0) {
    li.append(el("p", "sc-meta", details.join(" · ")));
  }

  const btns = el("div", "sc-btns");
  const answerBtn = el("button", "send sm sc-answer", t("scheduler.answer_here"));
  answerBtn.type = "button";
  const cancelBtn = el("button", "ghost sm sc-cancel", t("common.cancel"));
  cancelBtn.type = "button";
  btns.append(answerBtn, cancelBtn);
  li.append(btns);

  answerBtn.addEventListener("click", () => {
    answerBtn.disabled = true;
    cancelBtn.disabled = true;
    onAnswer();
  });
  cancelBtn.addEventListener("click", () => {
    answerBtn.disabled = true;
    cancelBtn.disabled = true;
    onCancel();
  });
  return li;
}

export function mountCodingGuard(chat, state, info) {
  state.keepCard = true;
  const card = buildCodingGuardCard({
    info,
    onAnswer: () => {
      card.remove();
      chat.dropUnsentUserNode(state);
      if (chat.controller || chat.starting || chat.compacting) {
        chat.queue?.push({ content: state.promptContent, attachments: state.promptAttachments, opts: { force: true } });
        return;
      }
      chat.sendContent(state.promptContent, state.promptAttachments, { force: true });
    },
    onCancel: () => {
      card.remove();
      chat.dropUnsentUserNode(state);
      if (chat.input.value === "" && state.promptContent) {
        chat.editPrompt(state.promptContent);
      }
    },
  });
  chat.list.append(card);
  chat.scroll(true);
}
