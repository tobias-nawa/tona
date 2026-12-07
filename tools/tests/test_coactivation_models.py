# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for the co-activation predictors, mixer, experiment suite, and CLI."""

import json
import math
import sys

import coact_mixer as cmix
import coact_models as cm
import coact_suite as cs
import coact_tables as ct
import coactivation as co
import numpy as np
from coact_trace import N_EXPERT, N_LAYER, N_LOOK, N_USED, Split, Trace


def make_trace(
    passes: int = 80,
    nb: int = 2,
    groups: list[str] | None = None,
    shift_regime: bool = False,
) -> Trace:
    """Synthetic trace with planted layer-to-layer shifts and optional code/text regime shift."""
    rng = np.random.default_rng(7)
    rows = passes * nb
    logits = np.zeros((rows, N_LAYER, N_EXPERT), np.float16)
    top = np.zeros((rows, N_LAYER, N_USED), np.uint8)
    look = np.zeros((rows, N_LAYER, N_LOOK), np.uint8)
    for p in range(passes):
        in_second = shift_regime and p >= passes // 2
        pool = np.arange(120, 140) if in_second else np.arange(0, 20)
        for b in range(nb):
            r = p * nb + b
            base = rng.choice(pool, N_USED, replace=False)
            for ly in range(N_LAYER):
                cur = (base + ly) % N_EXPERT
                nxt = (base + ly + 1) % N_EXPERT
                top[r, ly] = cur
                extra = np.arange(N_LOOK - N_USED) + 200
                look[r, ly] = np.concatenate([nxt, extra])
                logits[r, ly, cur] = np.float16(5.0) - np.arange(N_USED, dtype=np.float16) * np.float16(0.1)
    pass_start = np.arange(0, rows, nb, dtype=np.int64)
    if groups is None:
        return Trace(logits, top, look, pass_start)
    per_req = passes // len(groups)
    req_ids = np.repeat(np.arange(len(groups), dtype=np.int32), per_req * nb)
    if len(req_ids) < rows:
        req_ids = np.concatenate([req_ids, np.full(rows - len(req_ids), len(groups) - 1, np.int32)])
    return Trace(logits, top, look, pass_start, req_ids, list(groups))


def test_coact_models_predictors_and_edge_cases():
    tr = make_trace(passes=60, nb=2)
    train, test = np.arange(0, 80), np.arange(80, 120)
    sp = Split(tr, train, test)
    counts = ct.count(tr, train, max_d=5)
    src = tr.indicator(2)[test]

    pmi = cm.pmi_score(src, counts, 2, 1, normalize=False)
    npmi = cm.pmi_score(src, counts, 2, 1, normalize=True)
    cos = cm.cosine_score(src, counts, 2, 1)
    assert pmi.shape == npmi.shape == cos.shape == (len(test), N_EXPERT)
    assert not np.allclose(pmi, npmi)

    rules = cm.rule_prediction(src, counts, 2, 1, theta=0.5, support=5)
    assert rules.shape == (len(test), N_EXPERT) and rules.sum() > 0

    pruned = cm.lift_prune(cos, counts, 3, floor=100.0, seeds=3)
    assert pruned.shape == cos.shape and (pruned == 0).any()

    knn = cm.knn_scores(sp, 2, (1, 5, 60), hist=2, k=8)
    assert set(knn) == {1, 5} and knn[1].shape == (len(test), N_EXPERT)

    base = cm.chain_for_rows(tr, test, counts, 2, 1)
    ppm_l2 = cm.ppm_score(sp, 2, 1, base)
    ppm_l0 = cm.ppm_score(sp, 0, 1, cm.chain_for_rows(tr, test, counts, 0, 1))
    assert ppm_l2.shape == ppm_l0.shape == (len(test), N_EXPERT)
    assert cm._context_ids(tr, test, 0, 3) is None and cm._context_ids(tr, test, 1, 4) is None

    mk = cm.markov_score(tr, train, test, 2, 1, top_n=10)
    assert mk.shape == (len(test), N_EXPERT) and (mk > 0).any()

    r_set = cm.ridge_scores(sp, 2, (1, 2), hist=2, logits=False)
    r_log = cm.ridge_scores(sp, 2, (1,), logits=True)
    assert set(r_set) == {1, 2} and r_log[1].shape == (len(test), N_EXPERT)
    assert cm.ridge_scores(sp, N_LAYER - 1, (1, 2)) == {}


def test_coact_mixer_fits_and_evaluates():
    tr = make_trace(passes=40, nb=2)
    train, test = np.arange(0, 60), np.arange(60, 80)
    acc = cmix.mixer_experiment(tr, train, test, layers=[2, 4, N_LAYER - 1])
    assert set(acc.weights) == set(cmix.FEATURE_SETS)
    for name in cmix.FEATURE_SETS:
        row = acc.row(name, 1, "all", 10)
        assert row["recall"] > 0.5


def test_coact_suite_stability_online_sizes_boundary_and_partners():
    groups = ["codeA", "codeA", "codeB", "codeB", "text", "text", "long"]
    tr = make_trace(passes=70, nb=2, groups=groups, shift_regime=True)
    plan = cs.stability_plan(tr)
    assert {"codeA->codeB", "code->text", "text->code", "short->long", "code within", "text within"} == set(plan)

    train, test = np.arange(0, 80), np.arange(80, 140)
    on = cs.online_suite(tr, train, test, range(2, 4))
    assert "shipped halflife=None" in on and "empty halflife=500.0" in on
    assert "cold" in on["shipped halflife=5000.0"]["online"]["1"]

    sizes = cs.table_sizes(tr, train)
    assert sizes["pairs d=1..20"] == sum(N_LAYER - d for d in range(1, 21))
    assert 0.0 < sizes["nonzero_share_d1"] <= 1.0
    assert "markov1 (top-10 successors)" in sizes["macs_per_token_layer"]

    boundary = cs.code_text_boundary(tr)
    assert 20 <= boundary <= 55  # planted regime shift is at pass 35

    tr_same = make_trace(passes=80, nb=2, shift_regime=False)
    stats = cs.partner_stats(tr_same, np.arange(0, 100), np.arange(100, 160), layers=[2, 3])
    assert len(stats["bins"]) == len(cs.LIFT_BINS) - 1
    assert abs(sum(stats["pair_share"]) - 1.0) < 1e-6
    assert stats["best_partner_confidence_train"] > 0.0


def test_coactivation_helpers_and_at_precision():
    tr = make_trace(passes=40, nb=2)
    assert len(co.request_rows(tr, ["codeA"])) == tr.rows  # no request list -> all rows

    co.label_by_pass(tr, 20)
    assert tr.group == ["codeA", "codeB", "text", "text"]
    assert len(co.request_rows(tr, ["codeA"])) == 20
    assert len(co.request_rows(tr, ["text"], request_ids={2})) == 20
    even, odd = co.split_requests(tr, ["text"])
    assert len(even) == 20 and len(odd) == 20

    train, test = np.arange(0, 60), np.arange(60, 80)
    acc = co.run(tr, train, test, range(1, 3))
    js = co.to_json(acc)
    assert "chain" in js and "look+partner3" in js and "look+prune" in js and "path3" in js
    assert "rule0.5" in js and "mix" in js
    # In-range and out-of-range precision interpolation
    val = co.at_precision(acc, "chain", 1, "all", "recall", 0.5)
    assert not math.isnan(val)
    assert math.isnan(co.at_precision(acc, "chain", 1, "all", "recall", 1.5))
    assert math.isnan(co.at_precision(acc, "nonexistent", 1, "all", "recall", 0.5))


def test_coactivation_one_layer_near_end():
    tr = make_trace(passes=30, nb=2)
    train, test = np.arange(0, 40), np.arange(40, 60)
    counts = ct.count(tr, train)
    acc = ct.Acc()
    co.one_layer(tr, train, test, counts, N_LAYER - 2, acc)
    assert ("chain", 1, "all", 10) in acc.sums
    assert ("chain", 2, "all", 10) not in acc.sums


def test_coactivation_cli_single_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(co, "read_trace", lambda _p: make_trace(passes=80, nb=2))

    # 1. Default 2/3 split printing JSON to stdout
    monkeypatch.setattr(sys, "argv", ["coactivation.py", "dummy.bin", "--layers-step", "40"])
    assert co.main() == 0
    assert "marginal" in capsys.readouterr().out

    # 2. --devsplit + --within + --out
    out_single = tmp_path / "single.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coactivation.py",
            "d.bin",
            "--devsplit",
            "40",
            "--count",
            "text",
            "--within",
            "--layers-step",
            "40",
            "--out",
            str(out_single),
        ],
    )
    assert co.main() == 0
    assert "chain" in json.loads(out_single.read_text())

    # 3. --devsplit auto + --count/--test + --out
    out_auto = tmp_path / "auto.json"
    monkeypatch.setattr(co, "read_trace", lambda _p: make_trace(passes=80, nb=2, shift_regime=True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coactivation.py",
            "d.bin",
            "--devsplit",
            "auto",
            "--count",
            "codeA",
            "--test",
            "codeB",
            "--layers-step",
            "40",
            "--out",
            str(out_auto),
        ],
    )
    assert co.main() == 0
    assert "lookahead" in json.loads(out_auto.read_text())


def test_coactivation_cli_suite_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(co, "read_trace", lambda _p: make_trace(passes=80, nb=2))

    # --suite --only-mixer
    out_suite = tmp_path / "suite.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coactivation.py",
            "d.bin",
            "--devsplit",
            "40",
            "--suite",
            "--only-mixer",
            "--layers-step",
            "45",
            "--out",
            str(out_suite),
        ],
    )
    assert co.main() == 0
    suite_data = json.loads(out_suite.read_text())
    assert "mixer codeA->codeB" in suite_data and "online" in suite_data and "sizes" in suite_data

    # --suite with --log/--requests and stability plan (including empty-group skip)
    def fake_cut(trace, _log, _req):
        co.label_by_pass(trace, 40)

    monkeypatch.setattr(co, "cut_requests", fake_cut)
    monkeypatch.setattr(
        co,
        "stability_plan",
        lambda _t: {"codeA->codeB": (["codeA"], ["codeB"], False), "empty": (["missing"], ["codeB"], False)},
    )
    out_full = tmp_path / "suite_full.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coactivation.py",
            "d.bin",
            "--log",
            "l",
            "--requests",
            "r",
            "--suite",
            "--layers-step",
            "45",
            "--out",
            str(out_full),
        ],
    )
    assert co.main() == 0
    full_data = json.loads(out_full.read_text())
    assert "codeA->codeB" in full_data["experiments"] and "empty" not in full_data["experiments"]
