# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Aggregation and Markdown report of a page-reading run. No timings: the run checks answers, not speed."""

import statistics as st


def type_agreement(reference, got):
    """Block types of the answer against the reference blocks of the recorded run: F1 of the longest common
    subsequence of the two type sequences (order matters) and the share of reference blocks whose type matches."""
    a = [b["type"] for b in reference]
    b = [x.get("type") for x in got]
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    f1 = 1.0 if not a and not b else 2 * lcs / (len(a) + len(b))
    return {"type_f1": f1, "type_recall": lcs / len(a) if a else 1.0, "ref_blocks": len(a), "blocks": len(b)}


def _pct(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{100 * v[0]:.1f}"
    return f"{100 * st.mean(v):.1f} (sd {100 * st.pstdev(v):.1f}, {100 * min(v):.1f}-{100 * max(v):.1f})"


def summarize(rows):
    """Overall numbers of the pages that were read. cer_mean is the mean of the per-page rates, as in the comparison."""
    if not rows:
        return {"pages": 0}
    edits, chars = sum(r["edits"] for r in rows), sum(r["gt_chars"] for r in rows)
    return {
        "pages": len(rows),
        "cer_mean": st.mean(r["cer"] for r in rows),
        "cer_total": edits / max(1, chars),
        "cer_lenient_mean": st.mean(r["cer_len"] for r in rows),
        "word_f1_mean": st.mean(r["word_f1"] for r in rows),
        "type_f1_mean": st.mean(r["type_f1"] for r in rows if "type_f1" in r)
        if any("type_f1" in r for r in rows)
        else None,
    }


def render(label, rows, failed, source):
    """Markdown of one run: per page, per category, overall."""
    out = [
        f"### Page reading: {label}",
        "",
        f"Source of the answers: {source}. Pages scored: {len(rows)}, failed: {len(failed)}.",
        "",
    ]
    out += ["| page | CER % | lenient CER % | word F1 % | block types F1 % |", "|---|---|---|---|---|"]
    for r in rows:
        t = f"{100 * r['type_f1']:.1f}" if "type_f1" in r else "-"
        out.append(f"| {r['id']} | {100 * r['cer']:.1f} | {100 * r['cer_len']:.1f} | {100 * r['word_f1']:.1f} | {t} |")
    for f in failed:
        out.append(f"| {f['id']} | failed: {f['error']} | | | |")
    out += ["", "| group | n | CER % mean (sd, min-max) | block types F1 % |", "|---|---|---|---|"]
    groups = [(f"category {c}", [r for r in rows if r["cat"] == c]) for c in "abcdef"]
    groups += [(f"all {lang}", [r for r in rows if r["lang"] == lang]) for lang in ("de", "en")] + [("all", rows)]
    for name, g in groups:
        if g:
            out.append(f"| {name} | {len(g)} | {_pct([r['cer'] for r in g])} | {_pct([r.get('type_f1') for r in g])} |")
    s = summarize(rows)
    if s["pages"]:
        out += [
            "",
            f"Overall character error: {100 * s['cer_mean']:.2f}% as the mean of the pages, "
            f"{100 * s['cer_total']:.2f}% over all characters.",
        ]
    return "\n".join(out) + "\n"
