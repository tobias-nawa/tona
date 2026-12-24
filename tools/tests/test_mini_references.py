# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The mini models of every architecture in the offer: the generators cover every tensor role of the committed header,
the recorded references name every mini model, and the backend check parses what tona-check prints."""

import argparse
import dataclasses
import json
import re
import struct
from pathlib import Path

import backend_mini_check
import make_mini_model
import mini_token_check
import pytest
from mini_model import gguf_io, headers, inkling2, kolibri1, ministral3, tensors

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "mini-models"
SEED = 1


def roles(names) -> set[str]:
    return {re.sub(r"^blk\.\d+\.", "", n) for n in names}


def generated(model_id: str, types: dict) -> list:
    if model_id == "qwen4":
        return tensors.target_tensors(make_mini_model.QWEN4_SHAPE, types, SEED)
    _, _, module, shape = make_mini_model.SIMPLE[model_id]
    return module.model_tensors(shape(), types, SEED)


@pytest.mark.parametrize("model_id", ["qwen4", "inkling", "ministral", "kolibri"])
def test_generator_covers_every_role_of_the_header(model_id):
    _, src = headers.load_header(str(DATA / f"{model_id}.header.gguf.xz"))
    types = tensors.role_types(src)
    out = generated(model_id, types)
    assert roles(t.name for t in out) == roles(t.name for t in src)
    assert len({t.name for t in out}) == len(out)


@pytest.mark.parametrize("model_id", ["inkling", "ministral", "kolibri"])
def test_mini_models_stay_small(model_id):
    _, src = headers.load_header(str(DATA / f"{model_id}.header.gguf.xz"))
    out = generated(model_id, tensors.role_types(src))
    assert sum(t.nbytes for t in out) < 300 * 1024 * 1024


def test_unwritable_quant_types_are_replaced_in_the_role_list():
    src = [tensors.SourceTensor("blk.0.ffn_gate_exps.weight", [256, 8, 4], 19)]  # IQ1_S
    assert tensors.role_types(src)["ffn_gate_exps.weight"] == [16]


def test_every_mini_model_has_a_header_and_a_recorded_reference():
    want = json.loads((DATA / "expected" / "cpu.json").read_text())["models"]
    for model_id in mini_token_check.MODELS:
        base = make_mini_model.TIES[model_id][0] if model_id in make_mini_model.TIES else model_id
        assert (DATA / f"{base}.header.gguf.xz").exists(), model_id
        assert model_id in want, f"{model_id}: record again (python3 tools/mini_token_check.py record)"
        assert len(want[model_id]["runs"]) == len(mini_token_check.PROMPTS)


def test_inkling_loop_core_is_whole_blocks_inside_the_layers():
    s = inkling2.Shape()
    assert s.loop_start % s.res_block == 0 and s.loop_end % s.res_block == 0
    assert 0 < s.loop_start < s.loop_end <= s.n_layer and s.loop_count >= 2
    assert any(s.is_global(layer) and s.in_core(layer) for layer in range(s.n_layer))
    assert any(not s.is_global(layer) and s.in_core(layer) for layer in range(s.n_layer))


def test_bienenelfe_has_a_pool_layer_and_a_layer_that_shares_its_kv():
    s = kolibri1.Shape()
    assert "s" in s.pattern and "c" in s.pattern and s.pattern.index("s") < s.pattern.index("c")
    assert s.kv_source()[s.pattern.index("c")] == s.pattern.index("s")
    assert s.n_head >= 12 and s.head_dim % 16 == 0 and s.n_dense < s.n_layer


def test_ministral_temperature_scale_starts_inside_a_short_run():
    assert 0 < ministral3.Shape().yarn_orig_ctx < 128


# The lines of a real run of the Ministral mini on the card (tona-check, FP8 prefill off, widths 3, prefill 5)
GOOD = (Path(__file__).parent / "data" / "tona_check_hip_ministral_mini.txt").read_text()
RULE = backend_mini_check.RULES["hip"]


def test_backend_check_accepts_a_good_run():
    assert backend_mini_check.verdict(GOOD, RULE, True) == []


@pytest.mark.parametrize(("model_id", "failures"), [("coder", 0), ("qwen4", 0), ("ministral", 1)])
def test_a_prefill_layer_check_replaces_the_verdict_of_the_interval(monkeypatch, capsys, model_id, failures):
    wide = GOOD.replace("[-0.00378, +0.09914]", "[-0.00378, +0.45000]")
    monkeypatch.setattr(backend_mini_check, "oracle_noise", lambda exe, model: CALM)
    args = argparse.Namespace(backend="hip", no_prefill=False, strict=False)
    assert backend_mini_check.report(model_id, args, "ok", wide, "tona-check", "mini.gguf") == failures
    assert ("+0.45000" in capsys.readouterr().out) == (failures == 0)


def test_a_model_without_a_decode_layer_check_says_so(monkeypatch):
    monkeypatch.setattr(backend_mini_check, "check_prefill_layers", lambda a, model: (0, "prefill layers ok"))
    failed, line = backend_mini_check.layer_check(argparse.Namespace(backend="hip"), "qwen4", "mini.gguf")
    assert failed == 0 and "no layer verdict for the decode pass of qwen4 on hip" in line


def test_backend_check_gives_the_free_running_oracle_comparison_no_verdict():
    text = GOOD.replace("equal in 270,", "equal in 100,").replace("4.77e-02", "5.00e-01")
    assert backend_mini_check.verdict(text, RULE, True) == []


@pytest.mark.parametrize(
    ("old", "new", "word"),
    [
        ("0 not bit-identical", "3 not bit-identical", "bit-identical"),
        ("[-0.00378, +0.09914]", "[-0.00378, +0.59914]", "prefill against decode"),
    ],
)
def test_backend_check_names_each_failure(old, new, word):
    found = backend_mini_check.verdict(GOOD.replace(old, new), RULE, True)
    assert found and word in " ".join(found)


INTERVAL_LINE = "Prefill minus decode nll: mean +0.03226, 95% interval over 4 blocks of 64 tokens [-0.00378, +0.09914]"
HIGH = GOOD.replace("[-0.00378, +0.09914]", "[-0.22085, +5.77873]")  # 5.8 nat on a mean nll of 37.6 (limit 0.376)
CALM, NOISY = (0.004, 37.6), (8.78, 15.4)  # (largest end of the oracle's own interval, its mean nll)


def test_backend_check_rejects_a_prefill_without_an_interval():
    text = GOOD.replace(INTERVAL_LINE + "\n", "")
    found = backend_mini_check.verdict(text, RULE, True)
    assert found and "no interval" in " ".join(found)


def test_backend_check_fails_an_interval_over_the_limit_when_the_oracle_is_calm():
    found = backend_mini_check.verdict(HIGH, RULE, True, lambda: CALM, notes := [])
    assert found and "prefill against decode" in " ".join(found) and not notes


def test_backend_check_gives_no_verdict_when_the_oracle_alone_moves_the_mean_over_the_limit():
    found = backend_mini_check.verdict(HIGH, RULE, True, lambda: NOISY, notes := [])
    assert not found and len(notes) == 1 and "no verdict" in notes[0] and "8.780" in notes[0]


def test_backend_check_does_not_run_the_oracle_when_the_interval_is_inside_the_limit():
    def fail():
        raise AssertionError("the oracle noise is only needed above the limit")

    assert backend_mini_check.verdict(GOOD, RULE, True, fail, []) == []


def test_backend_check_without_prefill_ignores_the_prefill_line():
    text = "\n".join(line for line in GOOD.splitlines() if not line.startswith("Prefill"))
    assert backend_mini_check.verdict(text, RULE, False) == []
    assert backend_mini_check.verdict(text, RULE, True)


def test_backend_check_says_nothing_compared_when_no_model_runs(capsys):
    assert backend_mini_check.conclude("hip", 0, 0, 2) == 2
    assert "nothing compared" in capsys.readouterr().out
    assert backend_mini_check.conclude("hip", 0, 1, 2) == 0
    assert "identical on 1 of 2" in capsys.readouterr().out
    assert backend_mini_check.conclude("hip", 1, 1, 2) == 1
    assert "FAILED" in capsys.readouterr().out


def test_backend_check_counts_an_unsupported_model_as_not_compared(monkeypatch, tmp_path, capsys):
    exe = tmp_path / "tona-check"
    exe.write_text("")
    monkeypatch.setattr(backend_mini_check.mini_token_check, "build_model", lambda *a, **k: "model.gguf")
    monkeypatch.setattr(backend_mini_check, "run_one", lambda *a, **k: ("unsupported", 'unknown backend "hip"'))
    monkeypatch.setattr("sys.argv", ["x", "--backend", "hip", "--build", str(tmp_path), "--only", "inkling"])
    assert backend_mini_check.main() == 2
    out = capsys.readouterr().out
    assert "not supported on hip" in out and "nothing compared" in out and "identical" not in out


def test_llama_reference_fixture_and_tolerance():
    import llama_reference as lr

    ids = lr.token_ids()
    assert ids == lr.token_ids() and len(ids) == lr.IDS["count"]
    assert all(lr.IDS["low"] <= i < lr.IDS["high"] for i in ids)
    fixture = json.loads((DATA / "expected" / "llama.json").read_text())
    assert fixture["ids"] == lr.IDS and fixture["last"] == lr.LAST
    assert set(fixture["models"]) == set(lr.SHAPE) - set(lr.UNPROVEN)
    for model_id, entry in fixture["models"].items():
        assert len(entry["top"]) == lr.LAST
        for rows in entry["top"].values():
            assert len(rows) == lr.TOP
            assert [v for _, v in rows] == sorted((v for _, v in rows), reverse=True)
        # derived from FP32 rounding: below 1e-3 of the largest logit, above one rounding of a single dot product
        assert 2**-24 < lr.tolerance(model_id) < 1e-3


@pytest.mark.parametrize("name", sorted(p.name for p in DATA.glob("*.header.gguf.xz")))
def test_no_header_carries_a_vocabulary_of_a_publisher(name):
    kvs, _ = headers.load_header(str(DATA / name))
    by_key = {kv.key: kv for kv in kvs}
    assert len(by_key["tokenizer.ggml.merges"].raw) == 12  # element type and a count of 0
    assert b"<tona_" in by_key["tokenizer.ggml.tokens"].raw
    assert by_key["tokenizer.chat_template"].raw.endswith(b"{% endfor %}")
    assert (DATA / name).stat().st_size < 200_000


@pytest.mark.parametrize("model_id", sorted(make_mini_model.COMPACT))
def test_compact_models_are_small_and_their_vocabulary_matches(model_id, tmp_path):
    path = tmp_path / "m.gguf"
    make_mini_model.write_compact(model_id, str(DATA / f"{model_id}.header.gguf.xz"), str(path), SEED)
    assert path.stat().st_size < 64 * 1024 * 1024
    kvs, _ = gguf_io.read_header(str(path))
    by_key = {kv.key: kv for kv in kvs}
    n_tokens = struct.unpack_from("<Q", by_key["tokenizer.ggml.tokens"].raw, 4)[0]
    sizes = [int.from_bytes(kv.raw[:4], "little") for k, kv in by_key.items() if k.endswith(".vocab_size")]
    unpadded = [int.from_bytes(kv.raw[:4], "little") for k, kv in by_key.items() if k.endswith("vocab_size_unpadded")]
    # the token list is the unpadded vocabulary; llama.cpp refuses a list of another size
    assert n_tokens == (unpadded or sizes or [make_mini_model.COMPACT_VOCAB])[0] and all(s >= n_tokens for s in sizes)
    for k, kv in by_key.items():
        if k.endswith("_token_id") and kv.vtype == 4:
            assert int.from_bytes(kv.raw[:4], "little") < n_tokens, k
    assert make_mini_model.VOCAB is None  # the switch is reset after writing


def test_tie_models_have_zero_indexer_keys_and_nothing_else_zero():
    for model_id, (base, shape) in make_mini_model.TIES.items():
        _, src = headers.load_header(str(DATA / f"{base}.header.gguf.xz"))
        out = tensors.target_tensors(dataclasses.replace(shape, idx_zero=True), tensors.role_types(src), SEED)
        keys = [t for t in out if "indexer.k_proj" in t.name]
        assert keys and not any(any(bytes(t.make())) for t in keys), model_id
        queries = [t for t in out if "indexer.q_proj" in t.name]
        assert queries and all(any(bytes(t.make())) for t in queries), model_id


def test_llama_reference_margins_and_the_seeds_that_give_them():
    import llama_reference as lr

    assert {"coder", "qwen4"} == lr.SELECTING and set(lr.SEEDS) == lr.SELECTING
    # 230 times the F32 rounding of one score of 768 terms
    assert lr.MIN_GAP > 200 * 2**-24 * 768**0.5
    assert lr.gap_findings("coder", "margins router 4.4e-04 index 4.3e-04") == []
    assert len(lr.gap_findings("coder", "margins router 1e-05 index 0")) == 2
    assert lr.gap_findings("coder", "nothing")


def test_ties_models_differ_from_their_base_only_in_the_indexer_keys():
    for model_id, (base, _) in make_mini_model.TIES.items():
        assert base in mini_token_check.MODELS and mini_token_check.MODELS[model_id][0] == "mini-ties"


def test_count_index_ties_reads_a_trace(tmp_path):
    import count_index_ties

    def record(pos, name, values):
        raw = name.encode()
        return struct.pack("<II", pos, len(raw)) + raw + struct.pack(f"<I{len(values)}f", len(values), *values)

    path = tmp_path / "t.bin"
    path.write_bytes(record(7, "index_gap-1", [0.0]) + record(7, "index_gap-2", [0.25]) + record(7, "l_out-1", [1.0]))
    assert [(p, n, list(v)) for p, n, v in count_index_ties.records(str(path))][1] == (7, "index_gap-2", [0.25])
    assert count_index_ties.main([str(path)]) == 0


def test_bienenelfe_switch_of_the_pool_lies_inside_the_selection_run():
    """The model switches from token-by-token scoring to block summaries at pool_blocks * pool_block keys (16,384);
    the mini scales that down to just above the start of the selection, so a run sees the selection on both sides."""
    s = kolibri1.Shape()
    select_from = s.index_topk + 8 + 128  # keys: below this every key is attended
    switch = s.pool_blocks * s.pool_block
    assert select_from < switch < 176


# The medians per layer that tona-check --layers prefill printed for the Ornith mini (layers 3 and 7 have attention)
PREFILL_CLEAN = {1: 1.316e-2, 2: 1.256e-2, 3: 1.220e-2, 4: 1.227e-2, 5: 1.208e-2, 6: 1.236e-2, 7: 1.186e-2}
PREFILL_SCALED = {1: 1.316e-2, 2: 1.256e-2, 3: 2.012e-2, 4: 1.207e-2, 5: 1.233e-2, 6: 1.248e-2, 7: 1.913e-2}
PREFILL_LINEAR = [1, 2, 4, 5, 6]


def test_prefill_layer_verdict_sees_a_scaled_attention_at_its_layers():
    ok, text = backend_mini_check.prefill_verdict(PREFILL_CLEAN, PREFILL_SCALED, PREFILL_LINEAR)
    assert ok and "[3, 7]" in text


def test_prefill_layer_verdict_is_red_without_a_lift_and_for_a_moved_linear_layer():
    assert not backend_mini_check.prefill_verdict(PREFILL_CLEAN, PREFILL_CLEAN, PREFILL_LINEAR)[0]
    moved = {**PREFILL_SCALED, 5: 2.0e-2}
    ok, text = backend_mini_check.prefill_verdict(PREFILL_CLEAN, moved, PREFILL_LINEAR)
    assert not ok and "linear layers [5]" in text


def test_prefill_layer_verdict_is_red_for_an_uneven_clean_run():
    uneven = {**PREFILL_CLEAN, 6: 3.0e-2}
    assert not backend_mini_check.prefill_verdict(uneven, PREFILL_SCALED, PREFILL_LINEAR)[0]


def test_layer_check_of_the_cuda_backend_runs_the_prefill_part_only(monkeypatch):
    calls = []
    args = type("A", (), {"backend": "cuda"})()

    def stub(name):
        return lambda a, m: (calls.append(name), (0, name))[1]

    monkeypatch.setattr(backend_mini_check, "check_prefill_layers", stub("prefill"))
    monkeypatch.setattr(backend_mini_check, "check_tap_layers", stub("decode"))
    assert backend_mini_check.layer_check(args, "ornith", "m")[0] == 0
    assert calls == ["prefill"]
    args.backend = "hip"
    calls.clear()
    backend_mini_check.layer_check(args, "ornith", "m")
    assert sorted(calls) == ["decode", "prefill"]
