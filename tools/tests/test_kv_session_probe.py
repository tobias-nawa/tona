# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/kv_session_probe.py: the log parser and the comparison of the setup plan with the engine log."""

import kv_session_probe as k

LOG = (
    "KV cache (int8 rows): 88576 of 262144 cells of every attention layer in VRAM (0.99 GB per sequence), the rest in "
    "pinned RAM (2.00 GB)\n"
    "loaded ornith in 12.5 s: context 262144 (KV int8 3.10 GB in VRAM), VRAM 7.20 GB, 96 expert slots per layer, "
    "2.00 GB pinned\n"
)


def probe(**kw):
    base = {"tag": "ornith-int8", "model": "ornith-1.5-35b-a3b", "asked_context": 262144}
    base |= {"context": 262144, "vram_gb": 7.2}
    return base | kw


def setup(**kw):
    base = {
        "hardware": {"backend": "cuda-sm89", "class": "pc"},
        "room": {"vram_limit_gb": 7.5},
        "notes": [],
        "models": [{"id": "ornith-1.5-35b-a3b", "speed": {"settings": {"context_tokens": 262144}}}],
    }
    return base | kw


def test_parse_log_reads_the_loaded_and_split_lines():
    p = k.parse_log(LOG)
    assert p["context"] == 262144 and p["kv_format"] == "int8" and p["kv_where"] == "VRAM"
    assert p["split_hot_cells"] == 88576 and p["split_cold_gb"] == 2.0 and not p["split_cut"]
    assert p["pinned_gb"] == 2.0


def test_parse_log_without_lines_is_empty():
    assert k.parse_log("nothing\n") == {}


def test_compare_agrees():
    assert k.compare(setup(), [probe()]) == []


def test_compare_finds_the_differences():
    finds = k.compare(setup(hardware={"backend": "hip-gfx1200"}), [probe(vram_gb=9.0, context=65536)])
    assert len(finds) == 3
    assert any("not a CUDA" in f for f in finds)
    assert any("budget" in f for f in finds)
    assert any("planned 65536" in f for f in finds)


def test_compare_reads_a_setup_without_a_vram_limit_and_entries_that_are_not_objects():
    # 0.0 is "no limit" in the plan; a model entry may be a bare id, and "speed" may be a note instead of an object
    models = ["ornith-1.5-35b-a3b-note", {"id": "ornith-1.5-35b-a3b", "speed": "not measured"}]
    assert k.setup_models({"models": models}) == {}
    assert k.compare(setup(room={"vram_limit_gb": 0.0}, models=models), [probe(vram_gb=20.0)]) == []


def test_compare_names_a_missing_log_line():
    finds = k.compare(setup(), [{"tag": "x", "model": "m", "asked_context": 1}])
    assert finds == ["x: the engine log has no 'loaded' line"]


def test_summary_prints_the_log_tail_of_a_failed_step(tmp_path, capsys):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "a.log").write_text("\n".join(f"line {i}" for i in range(50)) + "\n")
    steps = tmp_path / "steps.tsv"
    steps.write_text("a\ttitle\tFAILED (time limit)\t5\t15\t0\t0\t90\nb\ttitle\tok\t1\t1\t0\t0\t90\n")
    ns = type("N", (), {"steps": str(steps)})
    assert k.cmd_summary(ns) == 0
    out = capsys.readouterr().out
    assert "line 49" in out and "line 19" not in out and "FAILED (time limit)" in out
