# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A tokenizer of our own for a mini model header, so the header carries no third-party vocabulary, merge list or chat
template: the 256 byte tokens of the GPT-2 byte-to-unicode table, then placeholder tokens up to the size of the real
vocabulary (the ids of the special tokens and the shape of the output matrix stay the same), no merges, a one-line
chat template."""

import struct

from . import gguf_io

TOKEN_KEYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.chat_template"}
TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
NORMAL, CONTROL = 1, 3
DROP = {"tokenizer.ggml.scores", "tokenizer.ggml.add_space_prefix"}


def byte_tokens() -> list[str]:
    """The reversible byte-to-character table of GPT-2 (printable bytes map to themselves, the rest above U+0100)."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars, extra = {}, 0
    for b in range(256):
        if b in keep:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + extra)
            extra += 1
    return [chars[b] for b in range(256)]


def special_ids(keys: dict[str, gguf_io.KV]) -> set[int]:
    return {
        int.from_bytes(keys[k].raw[:4], "little")
        for k in keys
        if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")
    }


def vocabulary(n: int, specials: set[int]) -> tuple[list[str], list[int]]:
    """n tokens: the byte tokens, placeholders, and the special ids named and typed as control tokens."""
    base = byte_tokens()
    tokens = [base[i] if i < 256 else f"<tona_{i}>" for i in range(n)]
    for i in specials:
        if i >= 256:
            tokens[i] = f"<tona_special_{i}>"
    return tokens, [CONTROL if i in specials else NORMAL for i in range(n)]


def move_specials(kvs: list[gguf_io.KV], n: int, unpadded: int | None) -> list[gguf_io.KV]:
    """The key-values for a vocabulary of n tokens: the special tokens move to its end, the size keys follow."""
    n_tok = unpadded or n  # the token list has the unpadded size; the output matrix has the padded one
    ids = sorted({int.from_bytes(kv.raw[:4], "little") for kv in kvs if kv.key.endswith("_token_id") and kv.vtype == 4})
    high = [i for i in ids if i >= 256]
    moved = {i: i if i < 256 else n_tok - len(high) + high.index(i) for i in ids}
    sizes = {"vocab_size": n, "vocab_size_unpadded": unpadded or n}
    out = []
    for kv in kvs:
        if kv.key.endswith("_token_id") and kv.vtype == 4:
            kv = gguf_io.KV(kv.key, kv.vtype, kv.elem, struct.pack("<I", moved[int.from_bytes(kv.raw[:4], "little")]))
        elif kv.vtype == 4 and kv.key.rsplit(".", 1)[-1] in sizes:
            kv = gguf_io.KV(kv.key, kv.vtype, kv.elem, struct.pack("<I", sizes[kv.key.rsplit(".", 1)[-1]]))
        out.append(kv)
    return out


def replace_tokenizer(
    kvs: list[gguf_io.KV], n_vocab: int | None = None, unpadded: int | None = None
) -> list[gguf_io.KV]:
    """The key-values with the vocabulary, token types, merges and chat template replaced by synthetic ones."""
    keys = {kv.key: kv for kv in kvs}
    if "tokenizer.ggml.tokens" not in keys:  # a source without a vocabulary has nothing to replace
        return kvs
    if n_vocab:  # a small vocabulary for a test model; the ids and sizes of the source no longer fit
        kvs = move_specials(kvs, n_vocab, unpadded)
        keys = {kv.key: kv for kv in kvs}
    n = (unpadded or n_vocab) or struct.unpack_from("<Q", keys["tokenizer.ggml.tokens"].raw, 4)[0]
    tokens, types = vocabulary(n, special_ids(keys))
    new = {
        "tokenizer.ggml.tokens": gguf_io.KV(
            "tokenizer.ggml.tokens",
            gguf_io.ARR,
            gguf_io.STR,
            struct.pack("<IQ", gguf_io.STR, n) + b"".join(gguf_io.encode_scalar(gguf_io.STR, t) for t in tokens),
        ),
        "tokenizer.ggml.token_type": gguf_io.KV(
            "tokenizer.ggml.token_type",
            gguf_io.ARR,
            gguf_io.I32,
            struct.pack("<IQ", gguf_io.I32, n) + b"".join(struct.pack("<i", t) for t in types),
        ),
        "tokenizer.ggml.merges": gguf_io.KV(
            "tokenizer.ggml.merges", gguf_io.ARR, gguf_io.STR, struct.pack("<IQ", gguf_io.STR, 0)
        ),
        "tokenizer.chat_template": gguf_io.KV(
            "tokenizer.chat_template", gguf_io.STR, -1, gguf_io.encode_scalar(gguf_io.STR, TEMPLATE)
        ),
    }
    new["tokenizer.ggml.model"] = gguf_io.KV(
        "tokenizer.ggml.model", gguf_io.STR, -1, gguf_io.encode_scalar(gguf_io.STR, "gpt2")
    )
    # scores and the space prefix belong to the SentencePiece form of a vocabulary; ours is byte level
    out = [new.get(kv.key, kv) for kv in kvs if kv.key not in DROP]
    return out
