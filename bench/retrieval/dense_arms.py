# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Dense, hybrid, rerank and late-interaction arms through the reference implementations of the models.

Needs the venv of README.md (sentence-transformers, transformers, torch, numpy); evaluate.py imports this file only when
such an arm is asked for. This is a research tool: the vectors it produces are the reference the product implementation
has to match (AGENTS.md rule 3), so everything goes through the model authors' own code paths.

Arm names:  dense:<model>[+dim=N][+int8]   cosine over chunk vectors, files ranked by their best chunk
            hybrid:<model>[+dim=N][+int8][+lex=bm25|both][+rrf=K][+w=W][+level=file]
                                           [+route=W][+qw=Q] (query-shape router: question -> qw, else W)
                                           Reciprocal Rank Fusion (k = 60) of that and a lexical ranking over the same
                                           chunks: SQLite FTS5 trigram (the proposed store), or own BM25 with lex=bm25
            lhybrid:<late model>[+same knobs]   late interaction fused with the lexical sides
            rerank:<model>:<reranker>[+rq]  top RERANK_TOP chunks of the hybrid arm re-scored by a cross-encoder
            late:<model>                   multi-vector model, MaxSim over all chunks
Models: see MODELS. Vectors are cached under work/retrieval/cache so a second run costs no encoding.
"""

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import rcorpus
import rlexical

CACHE = rcorpus.ROOT / "work/retrieval/cache"
RRF_K = 60
POOL = 100  # chunks per ranking that enter the fusion
RERANK_TOP = 30
QUERY_TASK = "Given a question about a software repository, retrieve the code or documentation that answers it"
MAX_CHUNK_TOKENS = 1024
ENCODERS: dict[tuple, object] = {}  # evaluate.py builds one arm per call; the encoders outlive the calls
QUERY_VECTORS: dict[tuple[int, str], np.ndarray] = {}
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    "provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str  # commit of the Hugging Face repository: the run names exactly these weights
    query_prompt: str | None = None  # text put before a query; None: the model's own prompt name below
    query_name: str | None = None
    doc_name: str | None = None
    kwargs: dict = field(default_factory=dict)


MODELS = {
    "qwen3-0.6b": Model(
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        query_prompt=f"Instruct: {QUERY_TASK}\nQuery:",
    ),
    "embeddinggemma2": Model(
        "google/embeddinggemma-2",
        "f9972ac22e696a105c482202646979e33e4b5a1e",
        query_name="CodeRetrieval",
        doc_name="Document",
    ),
    "jina-code-1.5b": Model(
        "jinaai/jina-code-embeddings-1.5b",
        "39aeb4fb9b60f930934c78ae5d749a46287c248a",
        query_name="nl2code_query",
        doc_name="nl2code_document",
    ),
    "lateon-edge": Model("lightonai/LateOn-Code-edge", "4bcdf5ed93f791259eb130b577a240f753d68dd8"),
    "lateon": Model("lightonai/LateOn-Code", "ace431824f35db231178fc602e33296784762a2e"),
}
RERANKERS = {"qwen3-0.6b": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473")}


def parse(arm: str) -> tuple[str, list[str], dict[str, str]]:
    head, *options = arm.split("+")
    kind, *names = head.split(":")
    return kind, names, dict(o.split("=") if "=" in o else (o, "1") for o in options)


def load_encoder(model: Model, dim: int | None, late: bool):
    import sentence_transformers as st
    import torch

    cls = st.MultiVectorEncoder if late else st.SentenceTransformer
    # float32: the reference numbers of the product implementation; the libraries would pick the stored bfloat16
    enc = cls(
        model.repo, revision=model.revision, truncate_dim=dim, model_kwargs={"dtype": torch.float32}, **model.kwargs
    )
    # 1024 tokens: a chunk is never cut inside a line, so one data line can hold 50k tokens; a batch of those
    # asked for 32 GiB in the first run (research/measurements/2026-11-30-retrieval-dense-stages.md). An index
    # truncates the same way; the lexical arms still see the whole chunk.
    enc.max_seq_length = min(getattr(enc, "max_seq_length", None) or MAX_CHUNK_TOKENS, MAX_CHUNK_TOKENS)
    return enc


def encode(encoder, model: Model, texts: list[str], is_query: bool) -> np.ndarray:
    """Normalised float32 vectors; long texts first so batches pad little."""
    name = model.query_name if is_query else model.doc_name
    prompt = model.query_prompt if is_query else None
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    vecs = encoder.encode(
        [texts[i] for i in order],
        prompt_name=name,
        prompt=prompt,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    out = np.empty_like(vecs, dtype=np.float32)
    out[order] = vecs
    return out


def to_int8(vecs: np.ndarray) -> np.ndarray:
    """Symmetric int8 per vector, returned dequantised: what an int8 store would score."""
    scale = np.abs(vecs).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    return (np.round(vecs / scale) * scale).astype(np.float32)


def chunk_vectors(texts_key: str, chunks: list[str], enc, model: Model, dim: int | None) -> tuple[np.ndarray, float]:
    """(vectors, seconds of encoding); a cache hit reports the seconds of the run that wrote the cache."""
    tag = hashlib.sha256(f"fp32{model.repo}{model.revision}{dim}{texts_key}".encode()).hexdigest()[:16]
    path = CACHE / f"{tag}.npy"
    seconds_file = CACHE / f"{tag}.seconds"
    if path.exists() and seconds_file.exists():
        return np.load(path), float(seconds_file.read_text())  # the encoding time of the run that made the cache
    start = time.perf_counter()
    vecs = encode(enc, model, chunks, is_query=False)
    seconds = time.perf_counter() - start
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    seconds_file.write_text(f"{seconds}\n")
    return vecs, seconds


QUESTION_WORDS = frozenset(
    ["how", "where", "which", "what", "why", "when", "who", "does", "do", "is", "are", "can", "should"]
)


def is_question(query: str) -> bool:
    words = query.split()
    return query.rstrip().endswith("?") or (bool(words) and words[0].lower() in QUESTION_WORDS)


def fuse(rankings: list[list], weights: list[float] | None = None, k: int = RRF_K) -> list:
    """Reciprocal rank fusion of any hashable ids; `weights` scale each ranking's share."""
    score: dict = {}
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + weight / (k + rank)
    return sorted(score, key=lambda i: (-score[i], str(i)) if not isinstance(i, int) else (-score[i], i))


def files_of(chunk_ids: list[int], owners: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for i in chunk_ids:
        seen.setdefault(owners[i], None)
    return list(seen)


class Reranker:
    def __init__(self, repo: str, revision: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.float32)
        self.model = self.model.to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def scores(self, query: str, docs: list[str]) -> list[float]:
        texts = [
            f"{RERANK_PREFIX}<Instruct>: {QUERY_TASK}\n<Query>: {query}\n<Document>: {d}{RERANK_SUFFIX}" for d in docs
        ]
        out: list[float] = []
        for start in range(0, len(texts), 8):
            batch = self.tok(
                texts[start : start + 8], padding=True, truncation=True, max_length=8192, return_tensors="pt"
            ).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**batch).logits[:, -1, :]
            pair = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).log_softmax(dim=1)
            out.extend(pair[:, 1].exp().tolist())
        return out


def token_counter(tokenizer) -> Callable[[str], int]:
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_arms(texts: dict[str, str], names: list[str], target: int, overlap: int) -> dict[str, dict]:
    arms: dict[str, dict] = {}
    key = hashlib.sha256("\0".join(f"{p}\0{t}" for p, t in sorted(texts.items())).encode()).hexdigest()
    for arm in names:
        kind, parts, options = parse(arm)
        model = MODELS[parts[0]]
        dim = int(options["dim"]) if "dim" in options else None
        late = kind in ("late", "lhybrid")
        enc_key = (parts[0], dim, late)
        if enc_key not in ENCODERS:  # one encoder per model and width: every arm of a run held its own copy in VRAM
            ENCODERS[enc_key] = load_encoder(model, dim, late)
        enc = ENCODERS[enc_key]
        chunks, owners = rcorpus.chunk_corpus(texts, target, overlap, token_counter(enc.tokenizer))
        ckey = f"{key}{target}{overlap}"
        if late:
            info = late_arm(enc, chunks, owners)
            if kind == "lhybrid":  # late interaction fused with the lexical sides, same knobs as the dense hybrid
                info = hybrid_arm(info, lexical_side(options, chunks, owners, arm), owners, options) | {
                    "build": info["build"],
                    "chunks": len(chunks),
                }
            arms[arm] = info
            continue
        vecs, build = chunk_vectors(ckey, chunks, enc, model, dim)
        vecs = to_int8(vecs) if "int8" in options else vecs
        arm_info = dense_arm(enc, model, vecs, owners)
        if kind in ("hybrid", "rerank"):
            arm_info = hybrid_arm(arm_info, lexical_side(options, chunks, owners, arm), owners, options)
        if kind == "rerank":
            arm_info = rerank_arm(arm_info, chunks, owners, Reranker(*RERANKERS[parts[1]]), "rq" in options)
        arm_info["build"] = build
        arm_info["chunks"] = len(chunks)
        arms[arm] = arm_info
    return arms


def dense_arm(enc, model: Model, vecs: np.ndarray, owners: list[str]) -> dict:
    def chunk_ids(query: str) -> list[int]:
        # one encoding per query and encoder: encoding every query once per arm filled the 24 GB card after about
        # 25,000 calls (allocated by PyTorch, not fragmentation)
        key = (id(enc), query)
        if key not in QUERY_VECTORS:
            QUERY_VECTORS[key] = encode(enc, model, [query], is_query=True)[0]
        return np.argsort(-(vecs @ QUERY_VECTORS[key]), kind="stable")[:POOL].tolist()

    return {"chunk_ids": chunk_ids, "search": lambda q: files_of(chunk_ids(q), owners)}


def lexical_side(
    options: dict[str, str], chunks: list[str], owners: list[str], arm: str
) -> list[Callable[[str], list[int]]]:
    """Ranked chunk ids of the lexical half(s) of a hybrid arm: trigram FTS5 (default), own BM25 (`lex=bm25`), both."""
    lex = options.get("lex", "trigram")
    sides: list[Callable[[str], list[int]]] = []
    if lex in ("bm25", "both"):
        bm25 = rlexical.Bm25(chunks, owners)
        sides.append(lambda q: [i for i, _ in bm25.chunk_scores(q, POOL)])
    if lex in ("trigram", "both"):
        name = hashlib.sha256(arm.encode()).hexdigest()[:8]
        fts = rlexical.Fts5(str(rcorpus.ROOT / f"work/retrieval/fts5-hybrid-{name}.db"), chunks, owners, "trigram")
        sides.append(lambda q: fts.chunk_ids(q, "or", POOL))
    return sides


def hybrid_arm(
    dense: dict, lexical: list[Callable[[str], list[int]]], owners: list[str], options: dict[str, str]
) -> dict:
    """RRF of the lexical and the dense ranking. Options: `rrf=<k>`, `w=<lexical weight>`, `level=file` (fuse file
    rankings, so a strong lexical file keeps its rank; the default fuses chunk rankings)."""
    k = int(options.get("rrf", RRF_K))
    base = float(options.get("w", 1.0))
    routed = float(options["route"]) if "route" in options else None
    asked = float(options["qw"]) if "qw" in options else base  # lexical weight on the question branch
    file_level = options.get("level") == "file"

    def weight_of(query: str) -> float:
        # route=W: anything but a question (a quote, an identifier, a heading) gets lexical weight W, a question
        # gets `qw` (default `w`); the router sees the query text only
        if routed is None:
            return base
        return asked if is_question(query) else routed

    def chunk_ids(query: str) -> list[int]:
        rankings = [side(query) for side in lexical] + [dense["chunk_ids"](query)]
        return fuse(rankings, [weight_of(query)] * len(lexical) + [1.0], k)

    def search(query: str) -> list[str]:
        if not file_level:
            return files_of(chunk_ids(query), owners)
        rankings = [files_of(side(query), owners) for side in lexical] + [files_of(dense["chunk_ids"](query), owners)]
        return fuse(rankings, [weight_of(query)] * len(lexical) + [1.0], k)

    return {"chunk_ids": chunk_ids, "search": search}


def rerank_arm(hybrid: dict, chunks: list[str], owners: list[str], reranker: Reranker, questions_only: bool) -> dict:
    """Rerank the top of the hybrid pool; `rq` leaves quotes, identifiers and headings on the hybrid order."""

    def search(query: str) -> list[str]:
        if questions_only and not is_question(query):
            return hybrid["search"](query)
        pool = hybrid["chunk_ids"](query)[:RERANK_TOP]
        scores = reranker.scores(query, [chunks[i] for i in pool])
        order = sorted(range(len(pool)), key=lambda j: -scores[j])
        return files_of([pool[j] for j in order], owners)

    return {"search": search}


def late_arm(enc, chunks: list[str], owners: list[str]) -> dict:
    """MaxSim of the query against every chunk with the model's own `similarity` (sentence-transformers 6)."""
    start = time.perf_counter()
    docs = enc.encode_document(chunks, batch_size=32)
    build = time.perf_counter() - start

    def chunk_ids(query: str) -> list[int]:
        scores = enc.similarity(enc.encode_query([query]), docs)[0]
        scores = scores.cpu().numpy() if hasattr(scores, "cpu") else np.asarray(scores)
        return np.argsort(-scores, kind="stable")[:POOL].tolist()

    return {
        "chunk_ids": chunk_ids,
        "search": lambda q: files_of(chunk_ids(q), owners),
        "build": build,
        "chunks": len(chunks),
    }
