# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A server start that restores its prompt from the SSD (TONA_PROMPT_CACHE per arm) computes no prompt token: its
prefill rate is 0. The report compares the metrics both arms measured and leaves that one out instead of dividing by
zero."""

import ab_report
from ab_stats import Plan


def warm_rounds(decode_b):
    return [
        {"A": {"prefill@86000": 0.0, "decode@86000": 9.4}, "B": {"prefill@86000": 0.0, "decode@86000": d}}
        for d in decode_b
    ]


def test_a_metric_that_is_zero_in_an_arm_is_left_out():
    assert ab_report.metric_names(warm_rounds([9.3, 9.2])) == ["decode@86000"]


def test_a_metric_zero_in_only_one_round_is_left_out_as_well():
    rounds = warm_rounds([9.3, 9.2])
    rounds[0]["A"]["prefill@86000"] = 190.0
    rounds[0]["B"]["prefill@86000"] = 191.0
    assert ab_report.metric_names(rounds) == ["decode@86000"]


def test_the_decision_runs_on_warm_rounds():
    out = ab_report.decide(warm_rounds([9.3, 9.3, 9.3]), Plan(), None, [("decode", -6.0, 2.0)])
    assert list(out) == ["decode@86000"]


def test_cold_rounds_keep_every_metric():
    rounds = [{"A": {"prefill@86000": 190.0, "decode@86000": 9.4}, "B": {"prefill@86000": 191.0, "decode@86000": 9.3}}]
    assert ab_report.metric_names(rounds) == ["prefill@86000", "decode@86000"]
