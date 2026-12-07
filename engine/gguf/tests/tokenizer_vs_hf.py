#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Compares the tokenizer against the model's own tokenizer.json (Hugging Face `tokenizers`): fixed texts, random texts.

Usage: engine/gguf/tests/tokenizer_vs_hf.py TONA_TOKENIZE MODEL.gguf TOKENIZER.json CORPUS [--fuzz N] [--write-golden F]
Needs `pip install tokenizers` (the reference implementation, not a dependency of the product). The ID sequences must
be equal; --write-golden stores texts and reference IDs for tests/data/inkling_tokens.json, which the unit test checks
without Python.
"""

import argparse
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent

# What the Inkling regex and chat scaffold add to the shared cases: contractions after words, digit groups of three,
# code, German, emoji and the chat tokens
EXTRA_CASES = [
    "It's don't WE'VE they'LL I'm you'd she'S x'ReY",
    "ſ'ſ 'ſ it'ſ",
    "1 12 123 1234 12345 1234567890 3.14159 1,000,000 v2.0-rc1",
    "x = 1234 + 56 * 7890",
    "def f(x):\n    return x**2\n\n\n# comment\nclass A:\n\tpass\n",
    'fn main() { println!("{}", 42); }\n',
    "for (int i = 0; i < n; ++i) { a[i] /= 2; } // done\n",
    "path/to/file.txt //comment /* block */ a/b\n/\n",
    "Größe, Straße, Übergang, Äpfel und Öl: Schön ist's hier. Ärger über ÄÖÜ äöü ß.",
    "Der Müller geht über die Brücke; 3 Äpfel kosten 1,50 €.",
    "🚀🔥👍🏽 👨‍👩‍👧‍👦 🇩🇪 😀😀😀 ok 🙂!",
    "aÉ aП Ab AB aB ABc ÀbÇ ǅx ʰa ǈ",
    "<|message_user|><|content_text|>Hello<|end_message|><|message_model|><|content_thinking|>x<|end_message|>",
    "<|message_model|>get_weather<|content_invoke_tool_json|>"
    '{"name":"get_weather","args":{"city":"Berlin"}}<|end_message|><|content_model_end_sampling|>',
    "<|unused_200054|><|content_image|><|endoftext|><|begin_of_text|>",
    "<|message_user",
    "<|fake|><|content_text|>",
]


def load_cases_module():
    spec = importlib.util.spec_from_file_location("tokenizer_cases", HERE / "tokenizer_vs_llamacpp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_texts(rng, fuzz, corpus):
    base = load_cases_module()
    texts = [c for c in base.CASES + EXTRA_CASES if "\ufffd" not in c or c == "\ufffd"]
    atoms = [*base.ATOMS, "'S", "'t", "'RE", "'ve", "'M", "'ll", "'D", "123", "7", "/", "//", "\n/", "<|end_message|>"]
    for _ in range(fuzz):
        texts.append("".join(rng.choice(atoms) for _ in range(rng.randint(1, 60))))
    for _ in range(max(10, fuzz // 10)):  # excerpts of the corpus with random boundaries
        i = rng.randrange(len(corpus) - 5000)
        texts.append(corpus[i : i + rng.randint(1, 5000)].decode("utf-8", errors="ignore"))
    return texts


def tona_ids(tool, model, texts, special):
    with tempfile.TemporaryDirectory(prefix="tona-tok-") as d:
        p = Path(d) / "cases.json"
        p.write_text(json.dumps(texts), encoding="utf-8")
        args = [tool, model, "--json", str(p)] + ([] if special else ["--no-special"])
        out = subprocess.run(args, capture_output=True, check=True).stdout
    return json.loads(out)


def hf_ids(tok, texts, special):
    # Special tokens in the text are matched by the added-token table; "none" is not a mode of the reference, so only
    # the mode with special tokens is compared (the pieces without them are covered by the chat test)
    assert special
    return [tok.encode(t, add_special_tokens=False).ids for t in texts]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tona"), ap.add_argument("model"), ap.add_argument("tokenizer_json"), ap.add_argument("corpus")
    ap.add_argument("--fuzz", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--write-golden")
    a = ap.parse_args()

    corpus = Path(a.corpus).read_bytes()
    texts = build_texts(random.Random(a.seed), a.fuzz, corpus)
    tok = Tokenizer.from_file(a.tokenizer_json)
    ours, want = tona_ids(a.tona, a.model, texts, True), hf_ids(tok, texts, True)
    fails = 0
    for k, (t, x, y) in enumerate(zip(texts, ours, want, strict=True)):
        if x != y:
            fails += 1
            i = next((j for j, (p, q) in enumerate(zip(x, y, strict=False)) if p != q), min(len(x), len(y)))
            print(f"MISMATCH case {k}: {t[:80]!r}\n  from index {i}: ours {x[i : i + 8]}, reference {y[i : i + 8]}")
    total = sum(len(y) for y in want)
    print(f"{len(texts)} texts, {total} tokens, {fails} mismatches")
    if a.write_golden and not fails:
        fixed = texts[: len(texts) - max(10, a.fuzz // 10) - a.fuzz]
        rows = [json.dumps({"text": t, "ids": y}) for t, y in zip(fixed, want, strict=False)]
        Path(a.write_golden).write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
        print(f"golden: {len(fixed)} fixed cases written")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
