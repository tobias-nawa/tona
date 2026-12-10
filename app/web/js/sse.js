// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hardened Server-Sent Events (SSE) stream reader for tona-app responses.

function stripLeadingSpace(s) {
  return s.startsWith(" ") ? s.slice(1) : s;
}

export function dispatchSSEBlock(block, onEvent) {
  let name = "message";
  const data = [];
  for (const rawLine of block.split("\n")) {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line.startsWith("event:")) {
      name = stripLeadingSpace(line.slice(6));
    } else if (line.startsWith("data:")) {
      data.push(stripLeadingSpace(line.slice(5)));
    }
  }
  if (data.length > 0) {
    try {
      onEvent(name, JSON.parse(data.join("\n")));
    } catch {
      // Ignore malformed SSE JSON frames so one corrupt frame cannot break the stream.
    }
  }
}

export async function readSSEStream(readableBody, onEvent) {
  const reader = readableBody.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const drain = () => {
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      dispatchSSEBlock(buffer.slice(0, end), onEvent);
      buffer = buffer.slice(end + 2);
    }
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      let chunk = decoder.decode(value, { stream: true });
      if (buffer.endsWith("\r") && chunk.startsWith("\n")) {
        buffer = `${buffer.slice(0, -1)}\n`;
        chunk = chunk.slice(1);
      }
      buffer += chunk.replace(/\r\n/g, "\n");
      drain();
    }
    buffer = `${buffer}${decoder.decode()}`.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    drain();
    if (buffer.trim() !== "") {
      dispatchSSEBlock(buffer, onEvent);
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}
