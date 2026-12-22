# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/lookback_excess.py on a hand-made session: four requests, one rewrite, one side request."""

import lookback_excess as L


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
