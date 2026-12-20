#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Renders the 40 pages of the page-reading set from the ground truth in bench/quality/ocr/pages.json.

    make_pages.py [--out work/ocr-eval/pages] [--chromium PATH] [--only ID,ID]

The texts are the ground truth itself (public-domain Project Gutenberg text, CC BY-SA 4.0 Wikipedia text with the
revision named in `sources`, and invented tables and invoices), so the set needs no download. Every page is rendered
from it as HTML by headless Chromium (A4, 144 dpi; scans of category e at their own dpi, then rotated, blurred and
noised with a seed taken from the page id) and compared with the sha256 in pages.json. The pixels depend on the
Chromium build and the Liberation fonts: the set of 2026-12-20 was made with Chrome for Testing 159.0.8154.6 and
Liberation Sans and Serif 2.x. A different build gives a different hash and the run then says so; the text is the same.
Needs numpy and Pillow for category e.
"""

import argparse
import hashlib
import html
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

PLAIN_CSS = (
    "body{font-family:'Liberation Serif';font-size:12.2pt;line-height:1.38;text-align:justify;hyphens:none}"
    "p{margin:0 0 .75em}"
)

TWOCOL_CSS = (
    "body{font-family:'Liberation Serif';font-size:10.6pt;line-height:1.32;text-align:justify}"
    "h1{font-family:'Liberation Sans';font-size:20pt;margin:0 0 .6em;text-align:left}"
    "h2{font-family:'Liberation Sans';font-size:12.5pt;margin:.7em 0 .25em;text-align:left}"
    ".cols{display:flex;gap:1.1cm}.cols>div{flex:1}p{margin:0 0 .6em}"
)

TABLE_CSS = (
    "body{font-family:'Liberation Sans';font-size:11.5pt}h1{font-size:16pt;margin:0 0 .8em}"
    "table{border-collapse:collapse;width:100%}th,td{border:1px solid #333;padding:.45em .6em}"
    "th{background:#e8e8e8}td.n{text-align:right}.note{margin-top:1em;font-size:10pt}"
)

INVOICE_CSS = (
    "body{font-family:'Liberation Sans';font-size:11pt}"
    ".from{font-size:9pt;text-decoration:underline;margin-bottom:1.6cm}"
    ".to{margin:.2cm 0 1.2cm;line-height:1.35}h1{font-size:22pt;margin:0 0 .5em}"
    "table{border-collapse:collapse}.kv td{padding:.15em 1.2em .15em 0}"
    ".pos{width:100%;margin:1.2em 0 .8em}"
    ".pos th{border-bottom:2px solid #000;text-align:left;padding:.4em}"
    ".pos td{border-bottom:1px solid #aaa;padding:.4em}td.n{text-align:right}"
    ".pos th:nth-child(n+3){text-align:right}.tot{margin-left:auto}"
    ".tot td{padding:.2em 0 .2em 1.6em}"
    ".tot tr:last-child td{font-weight:bold;border-top:2px solid #000}"
    ".pay{margin-top:1.5cm;line-height:1.5}"
)


def esc(s):
    return html.escape(s, quote=False)


def plain_page(gt):
    return "".join(f"<p>{esc(p)}</p>" for p in gt["text"].split("\n")), PLAIN_CSS


def twocol_page(gt):
    lines = gt["text"].split("\n")
    cols = [[(lines[1], lines[2]), (lines[3], lines[4])], [(lines[5], lines[6]), (lines[7], lines[8])]]
    cells = "".join("<div>" + "".join(f"<h2>{esc(h)}</h2><p>{esc(p)}</p>" for h, p in c) + "</div>" for c in cols)
    return f"<h1>{esc(lines[0])}</h1><div class=cols>{cells}</div>", TWOCOL_CSS


def table_page(gt):
    grid, lines = gt["table"]["grid"], gt["text"].split("\n")
    head, rows = grid[0], grid[2:]
    quarters = grid[1][1:4]
    th = [(head[0], 1, 2), (head[1], 3, 1), (head[4], 1, 2)]
    t = (
        "<table><thead><tr>"
        + "".join(f"<th colspan={c} rowspan={r}>{esc(x)}</th>" for x, c, r in th)
        + "</tr><tr>"
        + "".join(f"<th>{q}</th>" for q in quarters)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td{' class=n' if i else ''}>{esc(c)}</td>" for i, c in enumerate(row)) + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )
    return f"<h1>{esc(lines[0])}</h1>{t}<p class=note>{esc(lines[-1])}</p>", TABLE_CSS


def invoice_page(gt):
    ln = gt["text"].split("\n")
    kv = [tuple(x.split(": ", 1)) for x in ln[7:12]]
    labels, rows = gt["table"]["grid"][0], gt["table"]["grid"][1:]
    tot = [(f["key"], f["value"]) for f in gt["fields"][5:8]]  # fields: four of kv, IBAN, three totals, then lines
    bank, ib, frm = ln[-3], ln[-2], ln[-1]
    body = (
        f"<div class=top><div class=from>{esc(ln[0])}<br>{esc(ln[1])}<br>{esc(ln[2])}</div></div>"
        f"<div class=to>{esc(ln[3])}<br>{esc(ln[4])}<br>{esc(ln[5])}</div>"
        f"<h1>{esc(ln[6])}</h1><table class=kv>"
        + "".join(f"<tr><td>{esc(k)}:</td><td>{esc(v)}</td></tr>" for k, v in kv)
        + "</table>"
        "<table class=pos><thead><tr>"
        + "".join(f"<th>{esc(x)}</th>" for x in labels)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td{' class=n' if i > 1 else ''}>{esc(c)}</td>" for i, c in enumerate(r)) + "</tr>"
            for r in rows
        )
        + "</tbody></table><table class=tot>"
        + "".join(f"<tr><td>{esc(k)}</td><td class=n>{esc(v)}</td></tr>" for k, v in tot)
        + f"</table><p class=pay>{esc(bank)}<br>{esc(ib)}<br>{esc(frm)}</p>"
    )
    return body, INVOICE_CSS


BUILDERS = {"a": plain_page, "e": plain_page, "f": plain_page, "d": twocol_page, "b": table_page, "c": invoice_page}


def render(gt, body_css, out_png, chromium, work):
    body, css = body_css
    lang, dpi = gt["lang"], gt["dpi"]
    doc = (
        f"<!doctype html><html lang={lang}><meta charset=utf-8><style>@page{{size:A4;margin:0}}html{{background:#fff}}"
        f"body{{margin:0;padding:2.2cm 2.2cm;width:calc(210mm - 4.4cm)}}{css}</style><body>{body}</body></html>"
    )
    page = Path(work) / "page.html"
    page.write_text(doc, encoding="utf-8")
    subprocess.run(
        [str(chromium), "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={dpi / 96}",
         "--window-size=794,1123", f"--screenshot={out_png}", f"file://{page}"],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip


def degrade(png, seed):
    """Scanner look of category e: rotation of 1 to 2 degrees, blur, noise, shading."""
    import numpy as np
    from PIL import Image, ImageFilter

    r = random.Random(seed)
    im = Image.open(png).convert("L")
    ang = r.choice([-1, 1]) * r.uniform(1.0, 2.0)
    im = im.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=235)
    im = im.filter(ImageFilter.GaussianBlur(r.uniform(0.7, 1.1)))
    a = np.asarray(im, dtype=np.float32)
    a = a * 0.93 + 8 + np.random.default_rng(seed).normal(0, 9, a.shape)
    a = a - 14 * np.linspace(0, 1, a.shape[0])[:, None]  # shading gradient like a scanner lid
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB").save(png)


def find_chromium(given):
    for c in (given, shutil.which("chrome-headless-shell"), shutil.which("chromium"), shutil.which("chromium-browser")):
        if c and Path(c).is_file():
            return Path(c)
    raise SystemExit("no Chromium found: pass --chromium (headless shell of Chrome for Testing)")


def make_page(gt, out_dir, chromium, work):
    stage, n = int(gt["id"][1]), int(gt["id"].split("-")[1])
    png = Path(out_dir) / f"{gt['id']}.png"
    render(gt, BUILDERS[gt["cat"]](gt), png, chromium, work)
    if gt["cat"] == "e":
        degrade(png, 1000 * stage + n)
    return hashlib.sha256(png.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=run.DEFAULT_PAGES)
    ap.add_argument("--chromium")
    ap.add_argument("--only")
    args = ap.parse_args(argv)
    pages = run.select(run.load_pages(), args.only.split(",") if args.only else [])
    chromium = find_chromium(args.chromium)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    differ = []
    with tempfile.TemporaryDirectory() as work:
        for gt in pages:
            if make_page(gt, args.out, chromium, work) != gt["sha256"]:
                differ.append(gt["id"])
    print(f"{len(pages)} pages in {args.out}; hash differs from pages.json: {len(differ)}")
    if differ:
        print(
            "  " + ", ".join(differ) + "\n  (other Chromium or font build: the texts are the same, the pixels are not)"
        )
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
