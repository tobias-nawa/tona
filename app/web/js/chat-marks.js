// Time marks in an answer ("12:31") become buttons that jump to that place in the audio on the canvas.
import { parseTime } from "./canvas-codec.js";

const MARK = /\b\d{1,2}:\d{2}(?::\d{2})?\b/g;

// answerNodes splits the text at the time marks; jump(seconds) is called when one is clicked.
export function answerNodes(text, jump) {
  const nodes = [];
  let last = 0;
  for (const m of text.matchAll(MARK)) {
    const seconds = parseTime(m[0]);
    nodes.push(text.slice(last, m.index));
    const b = document.createElement("button");
    b.type = "button";
    b.className = "t";
    b.textContent = m[0];
    b.addEventListener("click", () => jump(seconds));
    nodes.push(b);
    last = m.index + m[0].length;
  }
  nodes.push(text.slice(last));
  return nodes.filter((n) => n !== "");
}
