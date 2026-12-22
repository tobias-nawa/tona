# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The mini models of every architecture in the offer: the generators cover every tensor role of the committed header,
the recorded references name every mini model, and the backend check parses what tona-check prints."""

import json
import re
from pathlib import Path

import backend_mini_check
import make_mini_model
import mini_token_check
import pytest
from mini_model import headers, inkling2, kolibri1, ministral3, tensors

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
        assert (DATA / f"{model_id}.header.gguf.xz").exists(), model_id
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


GOOD = """Backend hip, 25 prompt tokens, 192 generated
Check: 217 steps, top-1 equal in 217, worst relative deviation 1.20e-06
Widths (seed 3, 2 slots): 90 passes, 300 rows, 0 not bit-identical, save point at 70
Prefill against decode: 144 tokens prefilled, max |d nll| 2.00e-03; then 73 steps, top-1 equal in 73, worst 1.00e-06
"""
RULE = backend_mini_check.RULES["hip"]


def test_backend_check_accepts_a_good_run():
    assert backend_mini_check.verdict(GOOD, RULE, True) == []


@pytest.mark.parametrize(
    ("old", "new", "word"),
    [
        ("equal in 217,", "equal in 216,", "top-1"),
        ("1.20e-06", "5.00e-02", "deviation"),
        ("0 not bit-identical", "3 not bit-identical", "bit-identical"),
        ("2.00e-03", "2.00e-02", "nll"),
    ],
)
def test_backend_check_names_each_failure(old, new, word):
    found = backend_mini_check.verdict(GOOD.replace(old, new), RULE, True)
    assert found and word in " ".join(found)


def test_backend_check_without_prefill_ignores_the_prefill_line():
    text = "\n".join(line for line in GOOD.splitlines() if not line.startswith("Prefill"))
    assert backend_mini_check.verdict(text, RULE, False) == []
    assert backend_mini_check.verdict(text, RULE, True)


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
