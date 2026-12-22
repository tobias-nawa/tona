# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""How much a query word should count in the recall cover, from the tokenizer of the loaded model (#1637).

In a BPE vocabulary a word that is one token, and an early one, is common in the training text of every language the
model knows ("was", "wir", "als"); a word that falls apart into several tokens or sits late in the vocabulary is rare
("Rechnungslauf"). scale = 1 for words of several tokens and min(1, id / (alpha * vocabulary size)) for one token,
so common words count little in the cover. The token id stands for the merge rank (true for byte-level BPE
vocabularies whose ids follow the merges). Offline measurement: the engine would call its own tokenizer.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

WORD = re.compile(r"[^\W\d_]{3,}")


def words_of(texts):
    return sorted({w.lower() for t in texts for w in WORD.findall(t)})


_SIZES = {}


def vocabulary_size(gguf):
    if gguf not in _SIZES:
        from gguf import GGUFReader

        _SIZES[gguf] = len(GGUFReader(str(gguf), "r").fields["tokenizer.ggml.tokens"].data)
    return _SIZES[gguf]


_RANKS = {}


def merge_ranks(gguf):
    """{token id: index of the merge that makes the token}; tokens without a merge (bytes, added words) are absent."""
    if gguf not in _RANKS:
        from gguf import GGUFReader

        fields = GGUFReader(str(gguf), "r").fields
        tokens = [
            bytes(fields["tokenizer.ggml.tokens"].parts[i]).decode("utf8", "replace")
            for i in fields["tokenizer.ggml.tokens"].data
        ]
        merges = [
            bytes(fields["tokenizer.ggml.merges"].parts[i]).decode("utf8", "replace")
            for i in fields["tokenizer.ggml.merges"].data
        ]
        index = {m.replace(" ", "", 1): r for r, m in enumerate(merges)}
        _RANKS[gguf] = ({i: index[t] for i, t in enumerate(tokens) if t in index}, len(merges))
    return _RANKS[gguf]


def scales(texts, gguf, tokenize_bin, alpha, floor=0.0, by="id"):
    """{word: scale} for the words of the texts; alpha 0 switches the weighting off (empty result)."""
    if alpha <= 0:
        return {}
    words = words_of(texts)
    with tempfile.TemporaryDirectory(dir="work/tmp") as d:
        src = Path(d) / "w.json"
        src.write_text(json.dumps([" " + w for w in words]))
        out = subprocess.run(
            [str(tokenize_bin), str(gguf), "--json", str(src), "--no-special"],
            capture_output=True,
            text=True,
            check=True,
        )
    ids = json.loads(out.stdout)
    size = vocabulary_size(gguf)
    return {
        w: (1.0 if len(i) != 1 else max(floor, min(1.0, i[0] / (alpha * size))))
        for w, i in zip(words, ids, strict=True)
    }
