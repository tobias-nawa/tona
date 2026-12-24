# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/lookback_excess.py on a hand-made session: four requests, one rewrite, one side request."""

import json
import os
import time

import lookback_excess as L
import pytest


def msgs(*texts):
    return ("system", [(L.h({"role": "user", "content": t}), len(t)) for t in texts])


A, B, C = "a" * 400, "b" * 200, "c" * 100


def rows():
    def row(prompt, reused, computed, ttft):
        return dict(t="", label="probe", prompt=prompt, reused=reused, computed=computed, ttft=ttft)

    return [row(1000, 0, 1000, 4.0), row(1200, 1000, 200, 1.0), row(900, 300, 600, 6.0), row(50, 0, 50, 0.5)]


def test_excess_counts_only_what_was_computed_again():
    bodies = [msgs(A), msgs(A, B), msgs(A, B, C), ("other", [(L.h("x"), 10)])]
    out, ratio = L.analyse(rows(), bodies)
    s = L.summary(out, ratio)
    assert abs(ratio - 1.0) < 1e-9  # 200 tokens for 200 characters of the append-only step
    assert [e["excess"] for e in out] == [0, 0, 500, 0]
    assert out[2]["cause"] == "engine"
    assert s["side"] == 1 and s["side_computed"] == 50
    assert s["ttft"] == 11.5 and s["over5"] == 25


def test_a_changed_message_is_the_clients_rewrite():
    out, _ = L.analyse(rows()[:3], [msgs(A), msgs(A, B), msgs("S", C)])
    assert out[2]["cause"] == "client"


# A made-up run: five requests, one of them refused with 400, one side request that finishes before an earlier one,
# and the refusal in the same second as the request after it.
BASE = time.mktime((2026, 12, 23, 10, 0, 0, 0, 0, -1))
SUMMARY = "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools."
#            arrival, prompt tokens, text, service end, prefill s, generated tokens, generation s, refused
REQUESTS = [
    (0.0, 10000, "a", 3, 2.0, 40, 1.0, False),
    (10.0, 12000, "b", 43, 3.0, 3000, 30.0, False),  # a long answer, the side request below finishes first
    (12.0, 3000, SUMMARY, 20, 1.0, 400, 5.0, False),
    (50.1, 95000, "c", 50, 0.0, 0, 0.0, True),  # refused: the prompt is longer than the window
    (50.6, 20000, "d", 55, 4.0, 60, 1.0, False),  # arrives in the second of the refusal
]


def hms(t):
    return time.strftime("%H:%M:%S", time.localtime(BASE + t))


def write_run(path, with_refused_row):
    (path / "dump").mkdir()
    log = []
    for i, (arrival, prompt, text, _, _, _, _, _) in enumerate(REQUESTS):
        body = {
            "system": [{"type": "text", "text": "sys" if text != SUMMARY else "summarizer"}],
            "messages": [{"role": "user", "content": text + "x" * (int(prompt / 0.3) - len(text))}],
        }
        f = path / "dump" / f"{hms(arrival).replace(':', '-')}-{i:04d}.json"
        f.write_text(json.dumps(body))
        os.utime(f, (BASE + arrival, BASE + arrival))
    for _, prompt, _, end, prefill, gen, gen_s, refused in sorted(REQUESTS, key=lambda r: r[3]):
        if refused:
            if with_refused_row:
                log.append(f"{hms(end)} Request [probe]: refused, {prompt} prompt tokens, 92901 maximum")
            log.append(f"{hms(end)} POST /v1/messages → 400")
            continue
        log.append(
            f"{hms(end)} Request [probe]: {prompt} prompt tokens (0 reused, {prompt} computed in {prefill} s), "
            f"{gen} tokens in {gen_s} s = 1.0 tok/s"
        )
        log.append(f"{hms(end)} POST /v1/messages → 200")
    (path / "server.log").write_text("\n".join(log) + "\n")


def test_a_refused_request_is_paired_out_with_and_without_its_log_row(tmp_path):
    for name, with_row in (("new", True), ("old", False)):
        run = tmp_path / name
        run.mkdir()
        write_run(run, with_row)
        rows, bodies, refused = L.load(str(run))
        assert refused == 1 and len(rows) == 4 and len(bodies) == 4
        assert sorted(r["prompt"] for r in rows) == [3000, 10000, 12000, 20000]
        out, ratio = L.analyse(rows, bodies)
        s = L.summary(out, ratio, refused)
        # the side request (out of order in the log) is the only summary; the refused text is not marked as seen
        assert s["summaries"] == 1 and s["summary_gen"] == 400 and s["refused"] == 1
        assert s["n"] == 4 and s["busy_s"] == (2 + 1 + 3 + 30 + 1 + 5 + 4 + 1)


def test_a_pairing_that_is_not_unique_stops(tmp_path):
    run = tmp_path / "x"
    run.mkdir()
    write_run(run, False)
    for f in (run / "dump").glob("*.json"):  # every dump the same size: nothing tells the refused one apart
        f.write_text(json.dumps({"system": "s", "messages": [{"role": "user", "content": "z" * 40000}]}))
    with pytest.raises(L.pairing.PairingError):
        L.load(str(run))
