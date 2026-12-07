# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for the offline expert tier simulator (tools/expert_tier_sim.py)."""

import struct
import sys

import expert_tier_sim as ets
import pytest


def write_profile(path, counts: list[list[int]], magic: int = 0x50584549) -> None:
    layers = len(counts)
    experts = len(counts[0])
    flat = [v for row in counts for v in row]
    with open(path, "wb") as f:
        f.write(struct.pack("<III", magic, layers, experts))
        f.write(struct.pack(f"<{len(flat)}I", *flat))


def write_trace(path, passes: list[list[tuple[int, ...]]]) -> None:
    with open(path, "wb") as f:
        for ps in passes:
            for ly, union in enumerate(ps):
                f.write(bytes([ly, len(union), *union]))


def make_profile() -> list[list[int]]:
    return [[ets.N_EXPERT - e for e in range(ets.N_EXPERT)] for _ in range(ets.N_LAYER)]


def make_passes(n_pass: int = 20) -> list[list[tuple[int, ...]]]:
    passes = []
    for t in range(n_pass):
        # Mix of hot (0..3) and rotating cold experts (10..29)
        base = 10 + (t % 10)
        row = [(0, 1, 2, base, base + 10) for _ in range(ets.N_LAYER)]
        passes.append(row)
    return passes


def test_read_profile_valid_and_bad_magic(tmp_path):
    prof = make_profile()
    p = tmp_path / "prof.bin"
    write_profile(p, prof)
    got = ets.read_profile(str(p))
    assert len(got) == ets.N_LAYER and len(got[0]) == ets.N_EXPERT and got[0][0] == ets.N_EXPERT

    bad = tmp_path / "bad.bin"
    write_profile(bad, prof, magic=0xDEADBEEF)
    with pytest.raises(ValueError, match="version 1"):
        ets.read_profile(str(bad))


def test_read_trace_drops_incomplete_passes(tmp_path):
    passes = make_passes(3)
    p = tmp_path / "trace.bin"
    write_trace(p, passes)
    # Append a partial trailing pass (only layers 0 and 1)
    with open(p, "ab") as f:
        f.write(bytes([0, 2, 1, 2, 1, 2, 3, 4]))
    got = ets.read_trace(str(p))
    assert len(got) == 3 and got[0][0] == passes[0][0]


def test_vram_misses_scores_and_tiers():
    prof = make_profile()
    passes = make_passes(10)
    miss, hit_rate = ets.vram_misses(passes, prof, slots=4, warm=0.2)
    assert len(miss) == 8
    assert 0.0 < hit_rate < 1.0

    p_scores = ets.profile_scores(prof, slots=4, q=0.2)
    assert p_scores[(0, 0)] == pytest.approx(prof[0][0] * 0.2)
    assert p_scores[(0, 4)] == pytest.approx(prof[0][4])

    m_scores = ets.miss_scores(miss, 0, len(miss))
    order = ets.ranking(m_scores)
    assert len(order) == ets.N_LAYER * ets.N_EXPERT

    warm, cached, ssd = ets.tiers(miss, order, pin_n=100, cache_n=50)
    assert warm + cached + ssd == sum(len(m) for row in miss for m in row)
    assert warm > 0 and ssd >= 0


def test_lrfu_and_managed_cache():
    cache = ets.Lrfu(cap=2, half_life=10.0)
    assert not cache.touch((0, 1), 0)
    assert not cache.touch((0, 2), 0)
    assert cache.touch((0, 1), 1)  # touch (0, 1) again so (0, 2) is lowest
    assert not cache.touch((0, 3), 2)
    cache.evict()
    assert len(cache.state) == 2 and (0, 1) in cache.state and (0, 2) not in cache.state

    prof = make_profile()
    passes = make_passes(12)
    miss, _ = ets.vram_misses(passes, prof, slots=4, warm=0.0)
    ssd_small = ets.managed(miss, cap_n=20, half_life=20.0, lo=2)
    ssd_big = ets.managed(miss, cap_n=5000, half_life=20.0, lo=2)
    assert ssd_small >= ssd_big


def test_main_prints_summary_and_tables(tmp_path, monkeypatch, capsys):
    tr_path = tmp_path / "trace.bin"
    pr_path = tmp_path / "profile.bin"
    write_trace(tr_path, make_passes(12))
    write_profile(pr_path, make_profile())

    monkeypatch.setattr(
        sys,
        "argv",
        ["expert_tier_sim.py", str(tr_path), str(pr_path), "--tokens", "120", "--slots", "4", "--room", "0.2"],
    )
    ets.main()
    out = capsys.readouterr().out
    assert "passes 12" in out
    assert "managed LFU-decay cache of 0.2 GB" in out
    assert "room 0.2 GB" in out
    assert "online miss counts" in out
