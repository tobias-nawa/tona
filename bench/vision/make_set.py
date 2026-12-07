#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regenerate the 20 vision yardstick screenshots (needs chromium and matplotlib)."""

import pathlib
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pages import HTML_PAGES

OUT = pathlib.Path(__file__).parent / "images"


def shot(name, html, size):
    with tempfile.TemporaryDirectory() as d:
        src = pathlib.Path(d) / "p.html"
        src.write_text(html, encoding="utf-8")
        cmd = [
            "chromium-browser", "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
            f"--screenshot={OUT / (name + '.png')}", f"--window-size={size[0]},{size[1]}", src.as_uri(),
        ]  # fmt: skip
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def chart(name, draw, size=(9, 5.5)):
    fig, ax = plt.subplots(figsize=size, dpi=100)
    draw(ax)
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"))
    plt.close(fig)


def bar_months(ax):
    m = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
    ax.bar(m, [41, 48, 55, 83, 62, 59], color="#1565c0")
    ax.set_title("Monthly revenue (k EUR)")


def line_series(ax):
    x = list(range(0, 31))
    ax.plot(x, [10 + 0.4 * i for i in x], label="Baseline", color="#ef6c00")
    ax.plot(x, [10 + 0.9 * i for i in x], label="Tona", color="#1565c0")
    ax.set_xlabel("Day")
    ax.set_ylabel("Throughput")
    ax.legend()
    ax.set_title("Throughput over 30 days")


def pie_langs(ax):
    ax.pie([35, 30, 20, 15], labels=["Rust", "Python", "Go", "C#"], autopct="%d%%", startangle=90)
    ax.set_title("Share of repositories by language")


def barh_engines(ax):
    names = ["Engine A", "Engine B", "Engine C"]
    vals = [62, 71, 48]
    ax.barh(names, vals, color="#2e7d32")
    for i, v in enumerate(vals):
        ax.text(v + 1, i, str(v), va="center")
    ax.set_xlabel("tokens per second")
    ax.set_title("Decode speed")


CHARTS = {
    "chart-bar-months": bar_months,
    "chart-line-series": line_series,
    "chart-pie-languages": pie_langs,
    "chart-barh-engines": barh_engines,
}


def main():
    OUT.mkdir(exist_ok=True)
    for name, fn in HTML_PAGES.items():
        html, size = fn()
        shot(name, html, size)
    for name, draw in CHARTS.items():
        chart(name, draw)


if __name__ == "__main__":
    main()
