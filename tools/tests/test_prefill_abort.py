# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Every backend's prefill() asks the stop predicate at its chunk boundaries (Backend::set_prefill_abort).

Without the check a client that leaves in the middle of a long prompt still has the prompt computed to its end, and the
next request waits for it. A backend whose prefill() only forwards to another function (a runner, an engine, a helper
of the same class) passes through the callee: the callee is a definition of the same shape, a file of a prefill
engine, or a prefill_* helper of the same file, and all of them are checked here. A new backend that forgets the call
fails this test.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "engine" / "backends"
SUFFIXES = {".cpp", ".cu", ".hip", ".mm", ".h"}
# The definition of a prefill(tokens, n, nll...) of a backend, a runner or a forward pass
DEF = re.compile(
    r"\bprefill\(\s*const\s+int32_t\s*\*\s*\w+\s*,\s*int\s+\w+\s*,\s*std::vector<float>\s*\*\s*\w*[^)]*\)[^;{]*\{"
)
CHECKS = ("stop_prefill_if_asked", "throw_if_prefill_aborted", "prefill_stop_requested", "PrefillAborted", "aborted()")
# A body that hands the prompt to another function of the backend
FORWARDS = re.compile(r"(?:->|\.|\b)(?:prefill|prefill_chunked|prefill_forward|run_groups)\(")
# A prefill_* helper of the same file that the body calls; each of them has to check or hand the predicate on
HELPER = re.compile(r"(?<![.>\w])(prefill_\w+)\(\s*tokens\b")
HANDS_ON = ("&prefill_abort()",)
# A chunk loop of a prefill engine file
CHUNK_LOOP = re.compile(r"for \(int \w+ = 0; \w+ < (?:req\.)?n; \w+ \+= \w*chunk\w*\)")


def sources():
    for p in sorted(ROOT.rglob("*")):
        if p.suffix in SUFFIXES and "tests" not in p.parts and "third_party" not in p.parts:
            yield p, p.read_text(encoding="utf-8", errors="replace")


def body_of(text: str, start: int) -> str:
    depth = 0
    for i in range(start - 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return text[start:]


def helpers_ask(text: str, body: str) -> bool:
    """True when the body calls prefill_* helpers of this file and every one of them asks or hands the predicate on."""
    names = set(HELPER.findall(body))
    for name in names:
        m = re.search(rf"\bvoid\s+{name}\([^)]*\)[^;{{]*\{{", text)
        if not m or not any(c in body_of(text, m.end()) for c in CHECKS + HANDS_ON):
            return False
    return bool(names)


def test_every_prefill_definition_asks_the_predicate_or_forwards():
    found, bad = 0, []
    for p, text in sources():
        for m in DEF.finditer(text):
            found += 1
            body = body_of(text, m.end())
            if m.group(0).rstrip().endswith("= 0 {"):
                continue
            if not any(c in body for c in CHECKS) and not FORWARDS.search(body) and not helpers_ask(text, body):
                bad.append(f"{p.relative_to(ROOT)}: {text.count(chr(10), 0, m.start()) + 1}")
    assert found >= 20, "the pattern of a prefill definition no longer matches the backends"
    assert not bad, "prefill() without a stop check at a chunk boundary: " + ", ".join(bad)


def test_a_helper_without_a_check_is_found():
    body = "prefill_batched(tokens, n, nll);"
    asks = "void prefill_batched(const int32_t* tokens, int n) { throw_if_prefill_aborted(); }"
    silent = "void prefill_batched(const int32_t* tokens, int n) { run(tokens, n); }"
    assert helpers_ask(asks, body)
    assert not helpers_ask(silent, body)
    assert not helpers_ask("", body)


def test_every_prefill_engine_chunk_loop_asks_the_predicate():
    found, bad = 0, []
    for p, text in sources():
        if "prefill" not in p.name:
            continue
        for m in CHUNK_LOOP.finditer(text):
            found += 1
            if not any(c in text for c in CHECKS):
                bad.append(f"{p.relative_to(ROOT)}: {text.count(chr(10), 0, m.start()) + 1}")
    assert found >= 3, "the pattern of a chunk loop no longer matches the prefill engines"
    assert not bad, "chunk loop without a stop check: " + ", ".join(bad)
