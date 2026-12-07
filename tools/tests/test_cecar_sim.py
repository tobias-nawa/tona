# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import struct

import cecar_sim as cs
import numpy as np


def logits_for(top: list[int], rows: int = 1) -> np.ndarray:
    """Router logits where the experts in `top` win in the given order."""
    z = np.zeros((rows, cs.N_EXPERT), dtype=np.float32)
    for rank, e in enumerate(top):
        z[:, e] = 10.0 - rank
    return z


def write_router_trace(path, layers: list[int], n_passes: int, k: int = 4, truncate: bool = False) -> None:
    with open(path, "wb") as f:
        for t in range(n_passes):
            top = [(t + j) % 12 for j in range(k)]
            z = logits_for(top, rows=2)
            for ly in layers:
                f.write(struct.pack("BB", ly, 2) + z.tobytes() + z.tobytes())
        if truncate:
            f.write(struct.pack("BB", layers[0], 2) + b"\x00" * 16)


def test_topk_sets_best_first():
    z = logits_for([5, 3, 9])
    assert list(cs.topk_sets(z, 3)[0]) == [5, 3, 9]


def test_features_recency_and_count():
    f = cs.Features.new()
    f.use(np.array([4]))
    f.use(np.array([7]))
    x = f.vector()
    assert x[4, 0] > x[7, 0]  # expert 4 was used longer ago: larger log recency
    assert x[4, -1] == x[7, -1] == 1.0  # both used once: uses / largest use count


def test_belady_beats_lru_on_a_cyclic_trace():
    # 5 experts cycling through 4 slots: LRU always misses, Belady keeps three of them
    passes = [logits_for([t % 5]) for t in range(100)]
    lru = cs.run_policy(passes, 4, "lru", 1)[0]
    belady = cs.run_policy(passes, 4, "belady", 1)[0]
    assert lru == 0.0
    assert belady > 0.5


def test_lrfu_learned_and_full_protection():
    passes = [logits_for([(t % 6), (t + 1) % 6]) for t in range(60)]
    used = cs.used_matrix(passes, 2)
    x, y = cs.training_set(used, stride=3)
    w = cs.fit_logistic(x, y, steps=40)
    lrfu_hit, _ = cs.run_policy(passes, 4, "lrfu", 2)
    learned_hit, _ = cs.run_policy(passes, 4, "learned", 2, w)
    assert 0.0 <= lrfu_hit <= 1.0 and 0.0 <= learned_hit <= 1.0

    # All resident entries protected: admission skips without crashing
    layer = cs.Layer(2, "lru")
    layer.res[[0, 1]] = True
    protect = np.zeros(cs.N_EXPERT, bool)
    protect[[0, 1]] = True
    layer.admit(np.array([2]), protect)
    assert layer.res[0] and layer.res[1] and not layer.res[2]


def test_routing_without_a_bonus_keeps_the_original_selection():
    z = logits_for(list(range(10)))[0]
    res = np.zeros(cs.N_EXPERT, bool)
    res[:10] = True
    sel = cs.select(z, res, np.full(cs.N_EXPERT, 0.5), cs.Route(10, 10, 10, False))
    assert sorted(sel) == list(range(10))


def test_pruning_drops_non_resident_experts_below_tau():
    z = logits_for(list(range(10)))[0]
    res = np.zeros(cs.N_EXPERT, bool)
    res[:3] = True
    sel = cs.select(z, res, np.zeros(cs.N_EXPERT), cs.Route(10, 4, 10, False))
    assert sorted(sel) == [0, 1, 2, 3]  # three resident ones, plus the best-ranked non-resident one within tau


def test_bonus_select_and_parse_config():
    z = logits_for(list(range(12)))[0]
    res = np.zeros(cs.N_EXPERT, bool)
    res[[10, 11]] = True
    pr = np.linspace(0.1, 0.9, cs.N_EXPERT)
    r = cs.parse_config("bonus:10:4", k=10)
    assert r == cs.Route(10, 4, 10, True)
    sel = cs.select(z, res, pr, r)
    assert 11 in sel  # resident expert promoted by bonus

    r_prune = cs.parse_config("prune:0:6", k=10)
    assert r_prune == cs.Route(10, 6, 10, False)


def test_read_router_and_cli_main(tmp_path, capsys):
    tr = tmp_path / "trace.bin"
    write_router_trace(tr, layers=[0, 2], n_passes=60, k=4, truncate=True)
    data = cs.read_router(str(tr), {0})
    assert len(data[0]) == 60 and data[0][0].shape == (2, cs.N_EXPERT)

    # Half-split mode
    rc = cs.main([str(tr), "--slots", "6", "--k", "4", "--layers", "0", "--config", "prune:0:2", "bonus:2:2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "belady" in out and "prune:0:2" in out and "bonus:2:2" in out

    # Explicit --train mode
    tr_train = tmp_path / "train.bin"
    write_router_trace(tr_train, layers=[0], n_passes=30, k=4)
    rc2 = cs.main(
        [str(tr), "--train", str(tr_train), "--slots", "6", "--k", "4", "--layers", "0", "--config", "prune:0:2"]
    )
    assert rc2 == 0
    assert "weight mass lost" in capsys.readouterr().out
