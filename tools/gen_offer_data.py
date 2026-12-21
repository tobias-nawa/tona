#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Generates the C++ source with the offer data (data/modeldb/offer.json) for engine/offer/offer.h.

The installer and the client (tona) link the same library, so both show the same tasks, recommendations, language
verdicts and rates, each with its basis word and source. The size on disk of a model is not stored in the offer file:
it is the sum of the file sizes pinned in toolchain/models.toml, so the catalog stays the one source for it.
The output is a pure function of the two inputs (no date, no paths), so the release build stays reproducible.

  tools/gen_offer_data.py OUT.cpp [--offer FILE] [--models FILE]
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASIS = {
    "measured": "Measured",
    "provisional": "Provisional",
    "vendor": "Vendor",
    "independent": "Independent",
    "none": "None",
}
LEVEL = {"strong": "Strong", "weak": "Weak", "open": "Open"}


def lit(s: str) -> str:
    """C++ string literal of UTF-8 text: every non-ASCII byte as a 3-digit octal escape, so the source stays ASCII."""
    out = []
    for b in s.encode("utf-8"):
        c = chr(b)
        if c in '"\\':
            out.append("\\" + c)
        elif 32 <= b < 127:
            out.append(c)
        else:
            out.append(f"\\{b:03o}")
    return '"' + "".join(out) + '"'


def text(t: str | None) -> str:
    return lit(t or "")


def flag(b: bool) -> str:
    return "true" if b else "false"


def num(v: float | int | None) -> str:
    return "std::nullopt" if v is None else f"std::optional<double>{{{float(v)!r}}}"


def remark(r: dict) -> str:
    return f"{{{text(r['text'])}, Basis::{BASIS[r['basis']]}, {lit(r['source'])}, {text(r.get('brief'))}}}"


def rate(r: dict) -> str:
    return (
        f"{{{int(r['context_tokens'])}, {num(r.get('decode_tps'))}, {num(r.get('prefill_tps'))}, "
        f"Basis::{BASIS[r['basis']]}, {text(r['note'])}, {lit(r['source'])}, {int(r.get('agents', 1))}}}"
    )


def page_rate(r: dict | None) -> str:
    if r is None:
        return "std::nullopt"
    basis = f"Basis::{BASIS[r['basis']]}"
    return f"PageRate{{{float(r['pages_per_minute'])!r}, {basis}, {text(r['note'])}, {lit(r['source'])}}}"


def char_error(c: dict) -> str:
    v = c.get("char_error_pct")
    return "std::nullopt" if v is None else repr(float(v))


def verdict(lang: str, v: dict) -> str:
    return (
        f"{{{lit(lang)}, Level::{LEVEL[v['level']]}, Basis::{BASIS[v['basis']]}, "
        f"{text(v['detail'])}, {lit(v['source'])}}}"
    )


def lst(items: list[str]) -> str:
    return "{" + ",\n          ".join(items) + "}" if items else "{}"


def word_errors(c: dict) -> str:
    return lst([f"{{{lit(lang)}, {float(v)!r}}}" for lang, v in c.get("word_error_pct", {}).items()])


def card(model_id: str, c: dict, size: int, languages: list[str], maker: str, spoken: list[str]) -> str:
    lic = c["license"]
    policy = lic.get("use_policy", {})
    return (
        f"        {{{lit(model_id)}, {lit(c['name'])}, {lit(c['modeldb'])}, {size}ULL,\n"
        f"         {lst([verdict(k, c['languages'][k]) for k in languages])},\n"
        f"         {lst([remark(r) for r in c['strengths']])},\n"
        f"         {lst([remark(r) for r in c['weaknesses']])},\n"
        f"         {lst([rate(r) for r in c['rates']])},\n"
        f"         {{{text(lic['text'])}, {flag(lic['verified'])}, {lit(lic['source'])},\n"
        f"          {text(lic['name'])}, {lit(lic['url'])}, {text(lic.get('licence_note'))},\n"
        f"          {lit(lic['text_url'])}, {lit(policy.get('name', ''))}, {lit(policy.get('url', ''))},\n"
        f"          {lit(policy.get('sha256', ''))}, {lit(policy.get('read', ''))}}}, {flag(c.get('listed', True))},\n"
        f"         {lst([lit(t) for t in c.get('tasks', [])])},\n"
        f"         {lst([lit(a) for a in c.get('aliases', [])])}, {lit(maker)},\n"
        f"         {lst([lit(s) for s in spoken])},\n"
        f"         {word_errors(c)}, {page_rate(c.get('page_rate'))}, {char_error(c)}}}"
    )


def record_of(modeldb: str) -> dict:
    return json.loads((REPO / "data" / "modeldb" / "models" / f"{modeldb}.json").read_text())


def maker_of(modeldb: str) -> str:
    """The vendor of the modeldb record: the installer names who made a model next to its license."""
    return record_of(modeldb)["vendor"]


def spoken_of(modeldb: str) -> list[str]:
    """The languages the maker lists for the model (ISO 639-1 codes): the setup never picks a recorder for others."""
    return record_of(modeldb).get("languages", {}).get("natural", [])


def sizes(models: dict, ids: list[str]) -> dict[str, int]:
    out = {}
    for model_id in ids:
        if model_id not in models:
            sys.exit(f"{model_id}: not in toolchain/models.toml")
        out[model_id] = sum(int(f["size"]) for f in models[model_id]["files"])
    return out


def task(t: dict) -> str:
    return (
        f"        {{{lit(t['id'])}, {text(t['label'])}, {text(t['help'])}, {flag(t['status'] == 'available')}, "
        f"{text(t.get('coming_note'))}}}"
    )


def offer_row(o: dict) -> str:
    return (
        f"        {{{lit(o['task'])}, {lit(o['hw_class'])}, {lit(o['recommended'])}, {lit(o.get('alternative', ''))}, "
        f"{lit(o['source'])}}}"
    )


def hw_class(c: dict) -> str:
    return f"        {{{lit(c['id'])}, {text(c['label'])}, {lit(c['doc'])}, {flag(c['measured'])}}}"


def function(ret: str, name: str, rows: list[str]) -> str:
    body = ",\n".join(rows)
    head = f"const std::vector<{ret}>& {name}() {{\n    static const std::vector<{ret}> v = {{\n"
    return head + body + ",\n    };\n    return v;\n}\n"


def generate(offer: dict, models: dict) -> str:
    languages = [lang["id"] for lang in offer["languages"]]
    size = sizes(models, list(offer["models"]))
    parts = [
        "// Generated by tools/gen_offer_data.py from data/modeldb/offer.json and toolchain/models.toml. Do not edit.",
        '#include "offer/offer.h"',
        "",
        "namespace tona::offer {",
        "",
        function("HwClass", "hw_classes", [hw_class(c) for c in offer["hw_classes"]]),
        function(
            "Language", "languages", [f"        {{{lit(x['id'])}, {lit(x['label'])}}}" for x in offer["languages"]]
        ),
        function("Task", "tasks", [task(t) for t in offer["tasks"]]),
        function("Offer", "offers", [offer_row(o) for o in offer["offers"]]),
        function(
            "ModelCard",
            "model_cards",
            [
                card(k, v, size[k], languages, maker_of(v["modeldb"]), spoken_of(v["modeldb"]))
                for k, v in offer["models"].items()
            ],
        ),
        "}  // namespace tona::offer",
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--offer", default=str(REPO / "data" / "modeldb" / "offer.json"))
    ap.add_argument("--models", default=str(REPO / "toolchain" / "models.toml"))
    a = ap.parse_args()
    offer = json.loads(Path(a.offer).read_text())
    models = tomllib.loads(Path(a.models).read_text())
    Path(a.out).write_text(generate(offer, models))
    return 0


if __name__ == "__main__":
    sys.exit(main())
