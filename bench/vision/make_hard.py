#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regenerate the harder vision set (needs chromium and matplotlib): small text, dense pages, charts, several images in
one prompt and a question in the turn after the image. All content is invented; the answers are computed from the data
that draws the image, so `hard_questions.jsonl` is written by this script as well.
"""

import json
import pathlib
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pages import page

HERE = pathlib.Path(__file__).parent
OUT = HERE / "images"

# Seeded by hand: the values below are the ground truth of the questions
SERVICES = [("auth", 212, 0.4), ("billing", 187, 1.9), ("search", 341, 0.7), ("mail", 95, 0.2), ("export", 428, 3.1)]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
STACK = {"EU": [14, 18, 21, 19, 25, 27], "US": [22, 20, 26, 31, 29, 35], "Asia": [9, 12, 15, 17, 21, 24]}
POINTS = [("alpha", 1.2, 3.4), ("beta", 2.5, 1.1), ("gamma", 3.1, 4.8), ("delta", 4.4, 2.2), ("eps", 5.0, 3.9)]


def shot(name, html, size):
    with tempfile.TemporaryDirectory() as d:
        src = pathlib.Path(d) / "p.html"
        src.write_text(html, encoding="utf-8")
        cmd = [
            "chromium-browser",
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--screenshot={OUT / (name + '.png')}",
            f"--window-size={size[0]},{size[1]}",
            src.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def small_code():
    lines = ["import logging, time", "", "log = logging.getLogger('sync')", ""]
    for i in range(48):
        lines.append(f"def step_{i:02d}(x):  # stage {i}")
        lines.append(f"    return x + {i * 3 + 1}" if i != 31 else "    RETRY_LIMIT = 17  # then give up")
    body = "<pre>" + "\n".join(lines).replace("<", "&lt;") + "</pre>"
    return page(body, bg="#1e1e1e", fg="#d4d4d4", fs=11), (1100, 1000)


def small_table():
    rows = "".join(
        f"<tr><td>ord-{1000 + i}</td><td>{['Klein', 'Okafor', 'Silva', 'Novak', 'Haas'][i % 5]}</td>"
        f"<td>{(i * 37) % 900 + 100}.{(i * 11) % 100:02d}</td><td>{['paid', 'open', 'void'][i % 3]}</td></tr>"
        for i in range(60)
    )
    css = "table{border-collapse:collapse;font-size:10px;width:900px}td,th{border:1px solid #bbb;padding:2px 6px}"
    return page(
        f"<table><tr><th>Order</th><th>Customer</th><th>Total</th><th>State</th></tr>{rows}</table>", css=css
    ), (940, 960)


def dense_page():
    cards = "".join(
        f"<div style='border:1px solid #ccd;border-radius:8px;padding:10px;background:#fff'><b>{n}</b><br>"
        f"latency {ms} ms<br>errors {err} %</div>"
        for n, ms, err in SERVICES * 4
    )
    body = (
        "<div style='padding:30px'><h1>Service overview</h1>"
        f"<div style='display:grid;grid-template-columns:repeat(5,1fr);gap:12px'>{cards}</div>"
        "<p style='font-size:13px;color:#555'>Latency is the p95 over the last hour. "
        "Errors count 5xx responses.</p></div>"
    )
    return page(body, bg="#f4f6fa", fs=15), (1700, 760)


def chart_stacked(path):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=100)
    bottom = [0] * len(MONTHS)
    for (name, vals), colour in zip(STACK.items(), ("#1565c0", "#ef6c00", "#2e7d32"), strict=False):
        ax.bar(MONTHS, vals, bottom=bottom, label=name, color=colour)
        bottom = [b + v for b, v in zip(bottom, vals, strict=False)]
    ax.set_title("Orders by region (thousands)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_scatter(path):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=100)
    for n, x, y in POINTS:
        ax.scatter([x], [y], s=90)
        ax.annotate(n, (x, y), textcoords="offset points", xytext=(8, 6))
    ax.set_xlabel("load")
    ax.set_ylabel("latency")
    ax.set_title("Latency against load")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_small_legend(path):
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=100)
    xs = list(range(12))
    for i, name in enumerate(["north", "south", "east", "west"]):
        ax.plot(xs, [(i + 1) * x * 0.5 + i * 3 for x in xs], label=name)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Throughput per site")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    for name, fn in (
        ("hard-small-code", small_code),
        ("hard-small-table", small_table),
        ("hard-dense-page", dense_page),
    ):
        html, size = fn()
        shot(name, html, size)
    chart_stacked(OUT / "hard-chart-stacked.png")
    chart_scatter(OUT / "hard-chart-scatter.png")
    chart_small_legend(OUT / "hard-chart-legend.png")
    qs = questions() + multi_questions()
    (HERE / "hard_questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs), encoding="utf-8")


def questions():
    jan_may = STACK["US"][4]
    hi = max(POINTS, key=lambda p: p[2])[0]
    qs = [
        {
            "id": "hard-small-code",
            "q": "What value is RETRY_LIMIT set to? Answer with the number only.",
            "accept": ["17"],
            "kind": "small",
        },
        {
            "id": "hard-small-table",
            "q": "What is the total of order ord-1042? Answer with the number only.",
            "accept": [f"{(42 * 37) % 900 + 100}.{(42 * 11) % 100:02d}"],
            "kind": "small",
        },
        {
            "id": "hard-dense-page",
            "q": "Which service shows the highest error rate? Answer with the name only.",
            "accept": ["export"],
            "kind": "dense",
        },
        {
            "id": "hard-chart-stacked",
            "q": "In May, how many thousand orders came from the US? Answer with the number only.",
            "accept": [str(jan_may)],
            "kind": "chart",
        },
        {
            "id": "hard-chart-scatter",
            "q": "Which labelled point has the highest latency? Answer with the name only.",
            "accept": [hi],
            "kind": "chart",
        },
        {
            "id": "hard-chart-legend",
            "q": "Which site has the steepest line? Answer with the name only.",
            "accept": ["west"],
            "kind": "chart",
        },
    ]
    return qs


def multi_questions():
    # reuse of the first set for the multi-image prompts: pairs and a triple
    qs = [
        {
            "id": "multi-two-charts",
            "images": ["chart-bar-months", "hard-chart-stacked"],
            "q": "The first image shows monthly revenue, the second orders by region. In which "
            "month is the revenue highest in the first image? Answer with the month only.",
            "accept": ["sep"],
            "kind": "multi",
        },
        {
            "id": "multi-two-terminals",
            "images": ["term-git-log", "term-pytest-summary"],
            "q": "How many tests failed in the second image, and what is the subject of the "
            "newest commit in the first? Answer briefly.",
            "accept": ["3"],
            "kind": "multi",
        },
        {
            "id": "multi-three-ui",
            "images": ["ui-login-error", "ui-settings-toggles", "ui-table-orders"],
            "q": "The second image shows settings. Which one is switched off? Answer with the name only.",
            "accept": ["notifications"],
            "kind": "multi",
        },
        {
            "id": "followup-chart",
            "images": ["chart-bar-months"],
            "history": [
                {
                    "q": "What does this chart show? One short sentence.",
                    "a": "It shows monthly revenue in thousands of euros.",
                }
            ],
            "q": "Which month has the highest value? Answer with the month only.",
            "accept": ["sep"],
            "kind": "followup",
        },
        {
            "id": "followup-two-images",
            "images": ["term-docker-ps"],
            "history": [
                {"q": "Which containers are running?", "a": "web-front, pg-main and cache."},
                {"q": "Which port does pg-main expose?", "a": "Port 5432."},
            ],
            "q": "Which image does the container called cache use? Answer with the image only.",
            "accept": ["redis"],
            "kind": "followup",
        },
    ]
    return qs


if __name__ == "__main__":
    main()
