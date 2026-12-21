# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Offer gate: data/modeldb/offer.json is valid, every source exists and every model id is in the catalog.

Usage: offer.py [--root DIR]

The installer and the client show the numbers of this file ("one value, one source"), so a source that points nowhere,
a model the installer cannot fetch or a language without a verdict is a defect of the release, not of the page. Checks:

- the file validates against data/modeldb/offer.schema.json (needs the `jsonschema` package; the pre-commit hook
  installs it);
- every `source` that is no URL is a file of the repository (a path with `#` or `:` suffix is not allowed);
- every model id of `offers` and `models` is an entry of toolchain/models.toml with kind "model", and the record named
  in `modeldb` exists;
- an offer names a known task and hardware class, an available task has an offer for every measured class and a
  coming task has none, `alternative` differs from `recommended`, and one task and class have one offer;
- a speech-to-text model's `word_error_pct` equals the percentages its measured remarks show per language code, so the
  ranking and the page cannot drift apart;
- every model has a verdict for every language of the list; `open` carries basis `none` or `provisional`, `strong` and
  `weak` carry a basis that names where the verdict comes from;
- a model the installer offers (a recommendation or an alternative) has a licence it can show before the download: its
  modeldb record has `license.verified` true (the text was read from an official source of the rights holder that
  covers these weights: model repo, code repo or model card text) with that source recorded in `license.text_source`
  (URL and date) and repeated as `text_url` on the card, a name that is no "not stated", "none declared" or
  "no licence", and no `territorial_exclusion`, and is no research-only or evaluation-only licence; the card names the
  licence, links its text, and carries a `licence_note` when the record says commercial use is not simply "yes"
  (docs/contribute/licence-policy.md, section 4);
- a document reader's `char_error_pct` equals the percentage its measured remark names ("N% of characters wrong").
"""

import argparse
import json
import re
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

URL_PREFIXES = ("https://", "http://")
NO_LICENCE = re.compile(r"not stated|none declared|no licen[cs]e|unknown|unlicensed", re.IGNORECASE)
# Research-only and evaluation-only licences (Qwen Research License, Apple AMLR and similar): everyday use through Tona
# is not covered, so the user is not licensed (maintainer decision 2026-11-29). CC-BY-NC is not in this class.
RESEARCH_ONLY = re.compile(
    r"research[ -]?(only|licen[cs]e|use)|evaluation|amlr|machine learning research", re.IGNORECASE
)


def sources(node, where: str = "") -> Iterator[tuple[str, str]]:
    """Every (location, value) of a `source` or `doc` key below node."""
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{where}/{key}"
            if key in ("source", "doc") and isinstance(value, str):
                yield here, value
            else:
                yield from sources(value, here)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from sources(value, f"{where}[{i}]")


def check_sources(root: Path, offer: dict) -> list[str]:
    problems = []
    for where, value in sources(offer):
        if value.startswith(URL_PREFIXES):
            continue
        if not (root / value).is_file():
            problems.append(f"{where}: source {value!r} is no file of the repository")
    return problems


def check_models(root: Path, offer: dict, catalog: dict) -> list[str]:
    problems = []
    ids = set(offer["models"])
    for task_offer in offer["offers"]:
        for key in ("recommended", "alternative"):
            if key in task_offer:
                ids.add(task_offer[key])
    for model_id in sorted(ids):
        entry = catalog.get(model_id)
        if entry is None or entry.get("kind") != "model":
            problems.append(f"model {model_id!r} is no model entry of toolchain/models.toml")
        if model_id not in offer["models"]:
            problems.append(f"model {model_id!r} is offered but has no card under `models`")
    for model_id, card in offer["models"].items():
        if not (root / "data/modeldb/models" / f"{card['modeldb']}.json").is_file():
            problems.append(f"models/{model_id}: modeldb record {card['modeldb']!r} does not exist")
    return problems


def check_listing(root: Path, offer: dict) -> list[str]:
    """A card with no rate is only for a model that is not listed (or a document reader); an offered model is listed."""
    problems = []
    offered = set(offered_ids(offer))
    for model_id, card in offer["models"].items():
        listed = card.get("listed", True)
        reader = card.get("tasks") == ["documents"]  # its speed is a page rate, which stays unset until measured
        if listed and not card["rates"] and not reader:
            problems.append(f"models/{model_id}: a listed model needs at least one rate (or `listed: false`)")
        if model_id in offered and not listed:
            problems.append(f"models/{model_id}: an offered model cannot be `listed: false`")
    return problems


def offered_ids(offer: dict) -> list[str]:
    ids = []
    for task_offer in offer["offers"]:
        for key in ("recommended", "alternative"):
            if task_offer.get(key) and task_offer[key] not in ids:
                ids.append(task_offer[key])
    for model_id, card in offer["models"].items():
        if card.get("listed", True) and card.get("tasks") and model_id not in ids:
            ids.append(model_id)
    return ids


def check_licence(model_id: str, card: dict, record: dict) -> list[str]:
    """The licence of one offered model: the installer shows it before the download, so it must be known and usable."""
    lic = record.get("license", {})
    where = f"models/{model_id}: licence"
    problems = []
    if NO_LICENCE.search(lic.get("name", "")) or not lic.get("name"):
        problems.append(f"{where} {lic.get('name')!r}: a model without a stated licence is never offered")
    if RESEARCH_ONLY.search(lic.get("name", "")):
        problems.append(f"{where} {lic.get('name')!r} is research or evaluation only: never offered")
    if not lic.get("verified"):
        problems.append(f"{where} is not verified in the record (the licence text must be read): never offered")
    source = lic.get("text_source") or {}
    if lic.get("verified") and not (source.get("url") and source.get("read")):
        problems.append(f"{where} is verified but names no text_source (URL and date of reading) in the record")
    elif source.get("url") and card["license"].get("text_url") != source["url"]:
        problems.append(f"{where}: the card's text_url must be the record's text_source url {source['url']!r}")
    if lic.get("territorial_exclusion"):
        problems.append(f"{where} excludes a territory: Tona cannot know where the user lives, never offered")
    if lic.get("commercial_use") != "yes" and not card["license"].get("licence_note"):
        problems.append(
            f"{where} has conditions (commercial_use {lic.get('commercial_use')!r}), no licence_note on the card"
        )
    return problems


def check_licences(root: Path, offer: dict) -> list[str]:
    problems = []
    for model_id in offered_ids(offer):
        card = offer["models"].get(model_id)
        if card is None:
            continue  # check_models reports it
        path = root / "data/modeldb/models" / f"{card['modeldb']}.json"
        if path.is_file():
            problems += check_licence(model_id, card, json.loads(path.read_text()))
    return problems


def check_model_tasks(offer: dict, tasks: dict) -> list[str]:
    problems = []
    for model_id, card in offer["models"].items():
        for task_id in card.get("tasks", []):
            if task_id not in tasks:
                problems.append(f"models/{model_id}: unknown task {task_id!r}")
            elif tasks[task_id]["status"] != "available":
                problems.append(f"models/{model_id}: task {task_id!r} is coming and cannot be listed on a model")
    return problems


def check_offers(offer: dict) -> list[str]:
    problems = []
    tasks = {t["id"]: t for t in offer["tasks"]}
    classes = {c["id"]: c for c in offer["hw_classes"]}
    seen = set()
    for o in offer["offers"]:
        key = (o["task"], o["hw_class"])
        if key in seen:
            problems.append(f"offers: two offers for {key}")
        seen.add(key)
        if o["task"] not in tasks:
            problems.append(f"offers: unknown task {o['task']!r}")
        elif tasks[o["task"]]["status"] != "available":
            problems.append(f"offers: task {o['task']!r} is coming and must have no offer")
        if o["hw_class"] not in classes:
            problems.append(f"offers: unknown hardware class {o['hw_class']!r}")
        if o.get("alternative") == o["recommended"]:
            problems.append(f"offers {key}: the alternative equals the recommendation")
    for task_id, task in tasks.items():
        for class_id, hw in classes.items():
            if task["status"] == "available" and hw["measured"] and (task_id, class_id) not in seen:
                problems.append(f"tasks: {task_id!r} is available but has no offer for the measured class {class_id!r}")
    return problems + check_model_tasks(offer, tasks)


def check_verdicts(offer: dict) -> list[str]:
    problems = []
    languages = [lang["id"] for lang in offer["languages"]]
    if len(set(languages)) != len(languages):
        problems.append("languages: an id appears twice")
    for model_id, card in offer["models"].items():
        for lang in languages:
            verdict = card["languages"].get(lang)
            if verdict is None:
                problems.append(f"models/{model_id}: no verdict for language {lang!r} (use level open)")
                continue
            known = verdict["level"] != "open"
            if known and verdict["basis"] == "none":
                problems.append(f"models/{model_id}/{lang}: a verdict needs a basis, not none")
            if not known and verdict["basis"] not in ("none", "provisional"):
                problems.append(f"models/{model_id}/{lang}: open must not claim a basis ({verdict['basis']})")
        for lang in card["languages"]:
            if lang not in languages:
                problems.append(f"models/{model_id}: language {lang!r} is not in the language list")
    return problems


WORDS_WRONG = re.compile(r"(\d+(?:\.\d+)?)% ([A-Z]{2})\b")


def check_word_errors(offer: dict) -> list[str]:
    """The numbers the setup ranks speech-to-text models by equal the ones their measured remarks show."""
    problems = []
    for model_id, card in offer["models"].items():
        shown: dict[str, float] = {}
        for remark in card.get("strengths", []):
            if remark["basis"] == "measured":
                shown.update({code.lower(): float(n) for n, code in WORDS_WRONG.findall(remark["text"])})
        for code, value in card.get("word_error_pct", {}).items():
            if shown.get(code) != value:
                problems.append(
                    f"models/{model_id}: word_error_pct {code} is {value}, a measured remark shows {shown.get(code)}"
                )
    return problems


CHARS_WRONG = re.compile(r"(\d+(?:\.\d+)?)% of characters wrong")


def check_char_errors(offer: dict) -> list[str]:
    """The number a document reader's card shows as its quality equals the one its measured remark names."""
    problems = []
    for model_id, card in offer["models"].items():
        if "char_error_pct" not in card:
            continue
        shown = [
            float(n)
            for r in card.get("strengths", [])
            if r["basis"] == "measured"
            for n in CHARS_WRONG.findall(r["text"])
        ]
        if card["char_error_pct"] not in shown:
            problems.append(
                f"models/{model_id}: char_error_pct is {card['char_error_pct']}, measured remarks show {shown}"
            )
    return problems


def check_schema(root: Path, offer: dict) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return ["the jsonschema package is missing (pip install jsonschema)"]
    schema = json.loads((root / "data/modeldb/offer.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    return [f"schema {'/'.join(map(str, e.absolute_path))}: {e.message}" for e in validator.iter_errors(offer)]


def check(root: Path) -> list[str]:
    offer = json.loads((root / "data/modeldb/offer.json").read_text())
    problems = check_schema(root, offer)
    if problems:  # the other checks index into the structure the schema guards
        return problems
    catalog = tomllib.loads((root / "toolchain/models.toml").read_text())
    return (
        check_sources(root, offer)
        + check_models(root, offer, catalog)
        + check_offers(offer)
        + check_verdicts(offer)
        + check_word_errors(offer)
        + check_licences(root, offer)
        + check_listing(root, offer)
        + check_char_errors(offer)
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    problems = check(Path(ap.parse_args().root))
    for p in problems:
        print(f"offer: {p}", file=sys.stderr)
    if problems:
        print(f"offer: {len(problems)} violation(s). See data/modeldb/README.md (offer data).", file=sys.stderr)
        return 1
    print("offer: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
