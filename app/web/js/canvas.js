// The canvas of the open chat, in the right column (a sheet on a phone): blocks the user or the model added. This file
// loads them, runs the actions (edit, move, delete, history) and the time marks that jump to a place in the audio.
import { canvasApi as api, sourcesApi } from "./api.js";
import { HINTS, decode, encode } from "./canvas-codec.js";
import { bodyNode, el, header, typeName } from "./canvas-view.js";

const $ = (id) => document.getElementById(id);
const AUDIO = /\.(mp3|wav|ogg|oga|opus|m4a|aac|flac)$/i;
const IMAGE = /\.(png|jpe?g|gif|webp)$/i;
const TYPES = ["text", "table", "image", "audio", "transcript", "keypoints"];

export class Canvas {
  constructor() {
    this.chat = null;
    this.title = "";
    this.blocks = [];
    this.deleted = [];
    this.editing = null; // the block in the dialog, or null for a new one
    this.wire();
  }

  wire() {
    for (const id of ["cv-add", "cv-add-sheet"]) {
      $(id).addEventListener("click", () => this.openEditor(null));
    }
    for (const id of ["cv-deleted", "cv-deleted-sheet"]) {
      $(id).addEventListener("click", () => this.openDeleted());
    }
    $("blk-type").addEventListener("change", () => this.fields());
    $("blk-cancel").addEventListener("click", () => $("blk-dialog").close());
    $("blk-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.save();
    });
    $("blk-history-close").addEventListener("click", () => $("blk-history").close());
  }

  // open shows the canvas of a chat (null for none yet).
  async open(chat, title) {
    this.chat = chat;
    this.title = title || "New chat";
    if (!chat) {
      this.blocks = [];
      this.deleted = [];
      this.draw();
      return;
    }
    await this.reload();
  }

  setTitle(title) {
    this.title = title;
    this.draw();
  }

  notice(text) {
    for (const id of ["cv-notice", "cv-notice-sheet"]) {
      $(id).textContent = text;
      $(id).hidden = !text;
    }
  }

  async act(work) {
    try {
      this.notice("");
      await work();
    } catch (err) {
      this.notice(err.message || String(err));
    }
  }

  async reload() {
    if (!this.chat) {
      return;
    }
    const id = this.chat;
    await this.act(async () => {
      const res = await api.list(id);
      if (id === this.chat) {
        this.blocks = res.blocks;
        this.deleted = res.deleted;
        this.draw();
      }
    });
  }

  draw() {
    const n = this.blocks.length;
    const count = n === 0 ? "Empty" : `${n} ${n === 1 ? "block" : "blocks"}`;
    for (const suffix of ["", "-sheet"]) {
      $(`cv-title${suffix}`).textContent = this.title;
      $(`cv-count${suffix}`).textContent = count;
      const list = $(`cv-blocks${suffix}`);
      list.replaceChildren(...this.blocks.map((b, i) => this.card(b, i)));
      $(`cv-empty${suffix}`).hidden = n > 0;
      $(`cv-deleted${suffix}`).hidden = this.deleted.length === 0;
      $(`cv-deleted${suffix}`).textContent = `Deleted blocks (${this.deleted.length})`;
      $(`cv-add${suffix}`).disabled = !this.chat;
    }
  }

  card(b, i) {
    const box = el("div", "blk");
    box.dataset.id = b.id;
    const last = i === this.blocks.length - 1;
    const actions = [["Edit", () => this.openEditor(b)], ["History", () => this.openHistory(b)]];
    if (i > 0) {
      actions.push(["Up", () => this.move(b, i - 1)]);
    }
    if (!last) {
      actions.push(["Down", () => this.move(b, i + 1)]);
    }
    actions.push(["Delete", () => this.remove(b)]);
    box.append(header(b, actions), bodyNode(b, (t, source) => this.jump(t, source)));
    return box;
  }

  // canJump says whether a time mark in an answer has somewhere to go.
  canJump() {
    return this.blocks.some((b) => b.type === "audio" || b.type === "transcript");
  }

  // jump moves the audio to a second and shows the transcript line that is there. The audio of the same source is
  // preferred; the player in the visible column is used (the sheet's, on a phone, when it is open).
  jump(seconds, source) {
    const root = $("canvas-sheet").open ? $("canvas-sheet") : document.querySelector(".canvas");
    const players = [...root.querySelectorAll("audio")];
    const audio = players.find((a) => source && a.dataset.source === source) || players[0];
    if (audio) {
      audio.currentTime = seconds;
      audio.play().catch(() => null);
    }
    const rows = [...root.querySelectorAll(".ln")].filter((r) => Number(r.dataset.t) <= seconds);
    const row = rows[rows.length - 1];
    if (row) {
      row.scrollIntoView({ block: "center", behavior: "smooth" });
      row.classList.add("hit");
      setTimeout(() => row.classList.remove("hit"), 2500);
    }
  }

  async move(b, to) {
    await this.act(async () => {
      await api.move(this.chat, b.id, to);
      await this.reload();
    });
  }

  async remove(b) {
    await this.act(async () => {
      await api.remove(this.chat, b.id);
      await this.reload();
      this.notice(`Deleted "${b.title}". Deleted blocks (${this.deleted.length}) brings it back.`);
    });
  }

  // fields shows the inputs that belong to the type in the dialog.
  fields() {
    const type = $("blk-type").value;
    const media = type === "image" || type === "audio";
    $("blk-body-row").hidden = media;
    $("blk-source-row").hidden = !(media || type === "transcript");
    $("blk-caption-row").hidden = !media;
    $("blk-hint").textContent = HINTS[type] || "Choose a file from Sources.";
    this.sources(type);
  }

  async sources(type) {
    const select = $("blk-source");
    const want = type === "image" ? IMAGE : AUDIO;
    try {
      const { sources } = await sourcesApi.list("", "");
      const options = sources.filter((s) => want.test(s.name)).map((s) => new Option(s.name, s.id));
      const none = new Option(type === "transcript" ? "No audio" : "Choose a file", "");
      select.replaceChildren(none, ...options);
      if (this.editing && this.editing.content.source) {
        select.value = this.editing.content.source;
      }
    } catch (err) {
      $("blk-error").textContent = err.message;
      $("blk-error").hidden = false;
    }
  }

  openEditor(block) {
    this.editing = block;
    $("blk-error").hidden = true;
    $("blk-heading").textContent = block ? `Edit ${typeName[block.type].toLowerCase()}` : "Add a block";
    const type = $("blk-type");
    type.replaceChildren(...TYPES.map((t) => new Option(typeName[t], t)));
    type.value = block ? block.type : "text";
    type.disabled = block !== null;
    $("blk-title").value = block ? block.title : "";
    $("blk-body").value = block ? encode(block.type, block.content) : "";
    $("blk-caption").value = block ? block.content.caption || "" : "";
    this.fields();
    $("blk-dialog").showModal();
    $("blk-title").focus();
  }

  // content reads the dialog into block content; it throws a sentence for the user.
  content(type) {
    if (type === "image" || type === "audio") {
      const source = $("blk-source").value;
      if (!source) {
        throw new Error("Choose a file from Sources. Upload it there first.");
      }
      return { source, caption: $("blk-caption").value.trim() };
    }
    const c = decode(type, $("blk-body").value);
    return type === "transcript" ? { ...c, source: $("blk-source").value } : c;
  }

  async save() {
    const type = $("blk-type").value;
    try {
      const content = this.content(type);
      const title = $("blk-title").value.trim();
      if (this.editing) {
        await api.edit(this.chat, this.editing.id, { title, content, rev: this.editing.rev });
      } else {
        await api.add(this.chat, { type, title, content, after: "" });
      }
      $("blk-dialog").close();
      await this.reload();
    } catch (err) {
      $("blk-error").textContent = err.message || String(err);
      $("blk-error").hidden = false;
    }
  }

  async openHistory(b) {
    await this.act(async () => {
      const { versions } = await api.versions(this.chat, b.id);
      $("blk-history-title").textContent = `History of ${b.title}`;
      $("blk-history-list").replaceChildren(...versions.map((v, i) => this.versionRow(b, v, i === 0)));
      $("blk-history").showModal();
    });
  }

  versionRow(b, v, current) {
    const row = el("li", "vrow");
    const who = v.by === "you" ? "you" : "tona";
    row.append(el("span", "", `${new Date(v.time).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}, ${v.note} by ${who}`));
    if (current) {
      row.append(el("span", "muted", "current"));
    } else {
      const back = el("button", "textlink", "Restore");
      back.type = "button";
      back.addEventListener("click", async () => {
        $("blk-history").close();
        await this.act(async () => {
          await api.restore(this.chat, b.id, v.id);
          await this.reload();
        });
      });
      row.append(back);
    }
    return row;
  }

  openDeleted() {
    $("blk-history-title").textContent = "Deleted blocks";
    const rows = this.deleted.map((b) => {
      const row = el("li", "vrow");
      row.append(el("span", "", `${b.title} (${typeName[b.type].toLowerCase()})`));
      const back = el("button", "textlink", "Bring back");
      back.type = "button";
      back.addEventListener("click", async () => {
        $("blk-history").close();
        await this.act(async () => {
          await api.undelete(this.chat, b.id);
          await this.reload();
        });
      });
      row.append(back);
      return row;
    });
    $("blk-history-list").replaceChildren(...rows);
    $("blk-history").showModal();
  }
}
