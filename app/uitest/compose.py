# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Our picture and the design draft's picture of the same view, side by side in one file (<view>-compare.png). The
draw runs in the browser (canvas), so no image library is needed. Draft pictures are named like ours:
`<view>-<desktop|phone>.png`; a view without a draft picture is listed and skipped."""

from __future__ import annotations

import base64
from pathlib import Path

COMPOSE_JS = """
async ([ours, draft]) => {
  const load = (src) => new Promise((ok, no) => {
    const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src;
  });
  const [a, b] = await Promise.all([load(ours), load(draft)]);
  const gap = 24, label = 28, c = document.createElement("canvas");
  c.width = a.width + gap + b.width; c.height = Math.max(a.height, b.height) + label;
  const g = c.getContext("2d");
  g.fillStyle = "#e2e0da"; g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = "#1b2324"; g.font = "16px sans-serif";
  g.fillText("tona-app (this build)", 4, 19); g.fillText("design draft", a.width + gap + 4, 19);
  g.drawImage(a, 0, label); g.drawImage(b, a.width + gap, label);
  return c.toDataURL("image/png");
}
"""


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def side_by_side(browser, shots: Path, draft: Path) -> None:
    page = browser.new_context().new_page()
    missing = []
    for ours in sorted(shots.glob("*.png")):
        if ours.stem.endswith("-compare"):
            continue
        theirs = draft / ours.name
        if not theirs.exists():
            missing.append(ours.stem)
            continue
        uri = page.evaluate(COMPOSE_JS, [data_uri(ours), data_uri(theirs)])
        (shots / f"{ours.stem}-compare.png").write_bytes(base64.b64decode(uri.split(",", 1)[1]))
    if missing:
        print(f"NOTE  no draft picture for: {', '.join(missing)}")
