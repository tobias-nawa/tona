#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Build the frozen 550-item DE/EN/FR/ES/IT suite from Global-MMLU, MGSM, and local specs."""

import argparse
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from prompts import (
    IFEVAL_SPECS,
    LANGS,
    MGSM_IT,
    MGSM_PROMPTS,
    MMLU_PROMPTS,
    SEARCH_DIRECT,
    SEARCH_GROUNDED,
    SEARCH_MUST,
    SEARCH_TRAPS,
)

ASIA_KW = (
    "china",
    "chinese",
    "japan",
    "japanese",
    "india",
    "indian",
    "dynasty",
    "ming",
    "qing",
    "tang",
    "song",
    "tokugawa",
    "meiji",
    "mughal",
    "ottoman",
    "korea",
    "vietnam",
    "buddh",
    "confuc",
    "shogun",
    "samurai",
    "silk road",
    "mongol",
)
CS_SUBJECTS = (
    "world_religions",
    "global_facts",
    "high_school_government_and_politics",
    "jurisprudence",
    "philosophy",
    "moral_disputes",
)
SEED = 20261205


def _fetch_parquets(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        urls = [
            (
                f"gm_{lang}.parquet",
                f"https://huggingface.co/datasets/CohereLabs/Global-MMLU/resolve/main/{lang}/test-00000-of-00001.parquet",
            ),
        ]
        if lang != "it":
            urls.append(
                (
                    f"mgsm_{lang}.parquet",
                    f"https://huggingface.co/datasets/juletxara/mgsm/resolve/main/{lang}/test-00000-of-00001.parquet",
                )
            )
        for fname, url in urls:
            dst = raw_dir / fname
            if not dst.exists():
                urllib.request.urlretrieve(url, dst)


def _is_asian_history(row: dict) -> bool:
    if row["subject"] != "high_school_world_history":
        return False
    blob = " ".join(str(row[k]) for k in ("question", "option_a", "option_b", "option_c", "option_d")).lower()
    return any(kw in blob for kw in ASIA_KW)


def _pick_ids(rows: list[dict], common: set[str], used: set[str], pred, count: int, rng: random.Random) -> list[str]:
    pool = sorted(r["sample_id"] for r in rows if r["sample_id"] in common and r["sample_id"] not in used and pred(r))
    chosen = rng.sample(pool, count)
    used.update(chosen)
    return chosen


def _build_knowledge(raw_dir: Path, rng: random.Random) -> list[dict]:
    import pyarrow.parquet as pq

    gm = {
        lang: {r["sample_id"]: r for r in pq.read_table(raw_dir / f"gm_{lang}.parquet").to_pylist()} for lang in LANGS
    }
    en_rows = list(gm["en"].values())
    common = set(gm["en"]) & set(gm["de"]) & set(gm["fr"]) & set(gm["es"])
    used: set[str] = set()
    groups = [
        (
            "history_europe",
            _pick_ids(en_rows, common, used, lambda r: r["subject"] == "high_school_european_history", 7, rng),
        ),
        ("history_asia", _pick_ids(en_rows, common, used, _is_asian_history, 7, rng)),
        (
            "history_americas",
            _pick_ids(en_rows, common, used, lambda r: r["subject"] == "high_school_us_history", 6, rng),
        ),
        (
            "stem_cs",
            _pick_ids(en_rows, common, used, lambda r: r["subject"] == "college_computer_science", 4, rng)
            + _pick_ids(en_rows, common, used, lambda r: r["subject"] == "high_school_physics", 4, rng)
            + _pick_ids(en_rows, common, used, lambda r: r["subject"] == "high_school_chemistry", 4, rng),
        ),
        (
            "domain_prof",
            _pick_ids(en_rows, common, used, lambda r: r["subject"] == "professional_law", 6, rng)
            + _pick_ids(en_rows, common, used, lambda r: r["subject"] == "professional_medicine", 6, rng)
            + _pick_ids(en_rows, common, used, lambda r: r["subject"] == "high_school_macroeconomics", 4, rng),
        ),
        (
            "cultural_cs",
            _pick_ids(
                en_rows,
                common,
                used,
                lambda r: r.get("cultural_sensitivity_label") == "CS" and r["subject"] in CS_SUBJECTS,
                12,
                rng,
            ),
        ),
    ]
    out = []
    for sub, ids in groups:
        for sid in ids:
            for lang in LANGS:
                r = gm[lang][sid]
                prompt = (
                    f"{MMLU_PROMPTS[lang]}\n\n{r['question']}\n\n"
                    f"A) {r['option_a']}\nB) {r['option_b']}\nC) {r['option_c']}\nD) {r['option_d']}"
                )
                out.append(
                    {
                        "id": f"mmlu_{sub}_{sid.replace('/', '_')}_{lang}",
                        "pillar": "knowledge",
                        "subgroup": sub,
                        "lang": lang,
                        "sample_id": sid,
                        "subject": r["subject"],
                        "cultural_label": r.get("cultural_sensitivity_label", "-"),
                        "prompt": prompt,
                        "answer": r["answer"].strip().upper(),
                    }
                )
    return out


def _build_math(raw_dir: Path, rng: random.Random) -> list[dict]:
    import pyarrow.parquet as pq

    indices = rng.sample(range(250), 20)
    tables = {lang: pq.read_table(raw_dir / f"mgsm_{lang}.parquet").to_pylist() for lang in LANGS if lang != "it"}
    out = []
    for idx in indices:
        for lang in LANGS:
            if lang == "it":
                question = MGSM_IT[idx]
                answer = str(tables["en"][idx]["answer_number"])
            else:
                r = tables[lang][idx]
                question = r["question"]
                answer = str(r["answer_number"])
            out.append(
                {
                    "id": f"mgsm_{idx:03d}_{lang}",
                    "pillar": "math",
                    "subgroup": "mgsm",
                    "lang": lang,
                    "prompt": f"{MGSM_PROMPTS[lang]}\n\n{question}",
                    "answer": answer,
                }
            )
    return out


def _build_local() -> list[dict]:
    out = []
    for key, texts in SEARCH_MUST:
        for lang in LANGS:
            out.append(
                {
                    "id": f"search_must_{key}_{lang}",
                    "pillar": "web_search",
                    "subgroup": "search_must",
                    "lang": lang,
                    "prompt": texts[lang],
                    "expect_search": True,
                }
            )
    for key, texts, pat in SEARCH_DIRECT:
        for lang in LANGS:
            out.append(
                {
                    "id": f"search_direct_{key}_{lang}",
                    "pillar": "web_search",
                    "subgroup": "search_direct",
                    "lang": lang,
                    "prompt": texts[lang],
                    "expect_search": False,
                    "answer_regex": pat,
                }
            )
    for key, texts, snippets, pat in SEARCH_GROUNDED:
        for lang in LANGS:
            out.append(
                {
                    "id": f"search_grounded_{key}_{lang}",
                    "pillar": "web_search",
                    "subgroup": "search_grounded",
                    "lang": lang,
                    "prompt": texts[lang],
                    "snippets": snippets,
                    "answer_regex": pat,
                }
            )
    for key, texts, snippets in SEARCH_TRAPS:
        for lang in LANGS:
            out.append(
                {
                    "id": f"search_trap_{key}_{lang}",
                    "pillar": "web_search",
                    "subgroup": "search_trap",
                    "lang": lang,
                    "prompt": texts[lang],
                    "snippets": snippets,
                }
            )
    for key, texts, check in IFEVAL_SPECS:
        for lang in LANGS:
            out.append(
                {
                    "id": f"ifeval_{key}_{lang}",
                    "pillar": "instruction",
                    "subgroup": key,
                    "lang": lang,
                    "prompt": texts[lang],
                    "check": check,
                }
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the 550-item DE/EN/FR/ES/IT quality suite.")
    ap.add_argument("--raw-dir", default="work/bench/quality/raw", help="Cache directory for HF parquet files")
    ap.add_argument("--out", default="work/bench/quality/suite.jsonl", help="Output JSONL path")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _fetch_parquets(raw_dir)

    rng = random.Random(SEED)
    items = _build_knowledge(raw_dir, rng) + _build_math(raw_dir, rng) + _build_local()
    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items to {out_path}")
    print("By pillar:", Counter(x["pillar"] for x in items))
    print("By lang:  ", Counter(x["lang"] for x in items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
