// The chat in the middle: messages, the streaming answer, the compose box. Text is set with textContent only, so model
// output can never become markup.
import { send } from "./api.js";
import { answerNodes } from "./chat-marks.js";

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

function thinkingBlock(text) {
  const box = el("details", "thinking");
  box.append(el("summary", "", "Thinking"), el("div", "", text));
  return box;
}

// messageNode builds one message; the answer node keeps references to update it while it streams.
function messageNode(m, marks) {
  const li = el("li", `msg ${m.role}`);
  const parts = { li, thinking: null, text: el("span") };
  setText(parts.text, m, marks);
  if (m.reasoning) {
    parts.thinking = thinkingBlock(m.reasoning);
    li.append(parts.thinking);
  }
  for (const r of m.ran || []) {
    li.append(ranLine(r.text, r.failed));
  }
  li.append(parts.text);
  if (m.stopped) {
    li.append(el("span", "cut", "Stopped before the end."));
  }
  return parts;
}

// setText puts the text of a message in its span; in an answer, time marks become buttons that jump on the canvas.
function setText(span, m, marks) {
  if (m.role === "assistant" && marks && marks.can()) {
    span.replaceChildren(...answerNodes(m.content || "", marks.jump));
  } else {
    span.textContent = m.content || "";
  }
}

// ranLine is the quiet line for something the chat did: the first word in colour, as in the design draft.
export function ranLine(summary, failed) {
  const line = el("div", failed ? "ran-line failed" : "ran-line");
  const [verb, ...rest] = summary.split(" ");
  line.append(el("b", "", verb), ` ${rest.join(" ")}`);
  return line;
}

export class ChatView {
  constructor(callbacks) {
    this.cb = callbacks; // ensureChat(): Promise<id>, updated(meta), reload(id), engineDown(), canvas {can(), jump(), changed()}
    this.list = $("messages");
    this.input = $("input");
    this.controller = null;
    $("compose").addEventListener("submit", (ev) => {
      ev.preventDefault();
      this.submit();
    });
    this.input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        this.submit();
      }
    });
    this.input.addEventListener("input", () => this.grow());
    $("stop").addEventListener("click", () => this.controller?.abort());
  }

  grow() {
    // On a phone the mic stands where Send is until there is text
    $("compose").classList.toggle("has-text", this.input.value !== "");
    this.input.style.height = "auto";
    this.input.style.height = `${this.input.scrollHeight}px`;
  }

  show(chat) {
    $("chat-title").textContent = chat ? chat.title : "New chat";
    $("rename").disabled = !chat;
    $("delete").disabled = !chat;
    $("more").disabled = !chat;
    const nodes = (chat?.messages || []).map((m) => messageNode(m, this.cb.canvas).li);
    if (nodes.length === 0) {
      nodes.push(el("li", "welcome", "Ask anything. Chats stay on this PC."));
    }
    this.list.replaceChildren(...nodes);
    this.scroll();
  }

  // notice shows one line above the messages; kind "engine" lets the engine check clear its own line later.
  notice(text, kind = "") {
    this.noticeKind = text ? kind : "";
    $("notice").textContent = text || "";
    $("notice").hidden = !text;
  }

  scroll() {
    this.list.scrollTop = this.list.scrollHeight;
  }

  busy(on) {
    $("send").hidden = on;
    $("stop").hidden = !on;
    this.input.disabled = on;
    if (!on) {
      this.input.focus();
    }
  }

  async submit() {
    const content = this.input.value;
    if (this.controller || this.starting || content.trim() === "") {
      return;
    }
    this.notice("");
    let id;
    // A second Enter while the chat is being created must not create a second chat
    this.starting = true;
    try {
      id = await this.cb.ensureChat();
    } catch (err) {
      this.notice(err.message);
      return;
    } finally {
      this.starting = false;
    }
    this.list.querySelector(".welcome")?.remove();
    this.list.append(messageNode({ role: "user", content }).li);
    this.input.value = "";
    this.grow();
    await this.stream(id, content);
  }

  async stream(id, content) {
    const answer = messageNode({ role: "assistant", content: "" }, this.cb.canvas);
    answer.li.setAttribute("aria-busy", "true");
    this.list.append(answer.li);
    this.scroll();
    this.controller = new AbortController();
    this.busy(true);
    const state = { answer, text: "", reasoning: "" };
    try {
      await send(id, content, this.controller.signal, (name, data) => this.event(state, name, data));
    } catch (err) {
      this.failed(state, err);
    } finally {
      answer.li.removeAttribute("aria-busy");
      if (!state.text && !state.reasoning) {
        answer.li.remove();
      }
      $("status").textContent = "Answer complete.";
      this.controller = null;
      this.busy(false);
      this.cb.reload(id);
    }
  }

  event(state, name, data) {
    if (name === "start") {
      this.cb.updated(data);
    } else if (name === "delta") {
      this.delta(state, data);
    } else if (name === "tool") {
      state.answer.li.insertBefore(ranLine(data.summary, data.failed), state.answer.text);
      if (data.changed) {
        this.cb.canvas.changed();
      }
    } else if (name === "error") {
      this.notice(data.message);
    }
  }

  delta(state, data) {
    if (data.reasoning) {
      state.reasoning += data.reasoning;
      if (!state.answer.thinking) {
        state.answer.thinking = thinkingBlock("");
        state.answer.li.prepend(state.answer.thinking);
      }
      state.answer.thinking.lastChild.textContent = state.reasoning;
    }
    if (data.text) {
      state.text += data.text;
      setText(state.answer.text, { role: "assistant", content: state.text }, this.cb.canvas);
    }
    this.scroll();
  }

  failed(state, err) {
    if (err.name === "AbortError") {
      return;
    }
    if (err.code === "engine_down" || err.code === "engine_loading") {
      this.cb.engineDown();
      this.notice(err.message, "engine");
      return;
    }
    this.notice(err.message);
  }
}
