# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import json
from pathlib import Path

import model_status
import model_status_render
import modeldb_sync
import pytest
from conftest import ROOT
from test_modeldb_sync import synth_repo, write_json  # noqa: F401  (fixture)

STANDARDS = {
    "platforms": [{"id": "metal", "label": "Metal"}, {"id": "hip-linux", "label": "HIP, Linux"}],
    "standards": [
        {"id": "model-record", "scope": "shared", "level": "block", "auto": "model-record", "text": "t", "verify": "v"},
        {"id": "cpu-reference", "scope": "shared", "level": "report", "text": "t", "verify": "v", "kinds": ["text"]},
        {"id": "gpu-cross-check", "scope": "platform", "level": "report", "text": "t", "verify": "v"},
        {"id": "must-have", "scope": "platform", "level": "block", "text": "t", "verify": "v"},
        {"id": "experts", "scope": "platform", "level": "report", "text": "t", "verify": "v", "moe": True},
        {"id": "images", "scope": "platform", "level": "report", "text": "t", "verify": "v", "features": ["vision"]},
    ],
}
MODEL = "demo-q4"


def put(root: Path, part: str, data: dict) -> None:
    write_json(root / f"data/modeldb/status/{MODEL}/{part}.json", data)


def done(path: str = "README.md") -> dict:
    return {"state": "done", "evidence": [path, "#12"]}


@pytest.fixture
def repo(synth_repo: Path) -> Path:  # noqa: F811
    write_json(synth_repo / "data/modeldb/standards.json", STANDARDS)
    (synth_repo / "README.md").write_text("evidence\n", encoding="utf-8")
    put(synth_repo, "shared", {"kind": "text", "moe": False, "features": [], "platforms": ["hip-linux"]})
    put(synth_repo, "hip-linux", {"cells": {"must-have": done()}})
    model_status_render_write(synth_repo)
    return synth_repo


def model_status_render_write(root: Path) -> None:
    offer, catalog, records = model_status_render.load_inputs(root)
    out = root / model_status_render.OVERVIEW
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(model_status_render.overview(root, offer, catalog, records), encoding="utf-8")


def problems(root: Path) -> list[str]:
    return modeldb_sync.check(root)


def test_valid_status_passes_and_gaps_are_only_reported(repo: Path):
    assert problems(repo) == []
    offer, catalog, records = model_status_render.load_inputs(repo)
    lines = model_status.gap_lines(repo, MODEL, offer, catalog, records)
    assert f"{MODEL} shared cpu-reference unknown" in lines
    assert f"{MODEL} hip-linux gpu-cross-check unknown" in lines
    assert not any("experts" in line or "images" in line for line in lines)  # do not apply to this model


def test_offered_model_without_status_blocks(repo: Path):
    for f in (repo / f"data/modeldb/status/{MODEL}").glob("*.json"):
        f.unlink()
    assert any("needs shared.json" in p for p in problems(repo))


def test_platform_without_file_blocks(repo: Path):
    put(repo, "shared", {"kind": "text", "platforms": ["hip-linux", "metal"]})
    assert any("metal.json: missing" in p for p in problems(repo))


def test_block_standard_open_blocks(repo: Path):
    put(repo, "hip-linux", {"cells": {}})
    assert any("'must-have' must be done" in p for p in problems(repo))


@pytest.mark.parametrize(
    ("cell", "text"),
    [
        ({"state": "done"}, "done needs evidence"),
        ({"state": "done", "evidence": ["#12"]}, "done needs evidence"),
        ({"state": "done", "evidence": ["no/such/file.md"]}, "no file of the repository"),
        ({"state": "done", "evidence": ["../outside"]}, "no file of the repository"),
        ({"state": "in-work"}, "in-work needs the ref"),
        ({"state": "missing"}, "missing needs the ref"),
        ({"state": "in-work", "ref": "soon"}, "like #123"),
        ({"state": "not-useful", "reason": "no"}, "full sentence"),
        ({"state": "bogus"}, "needs a state"),
    ],
)
def test_malformed_cells_block(repo: Path, cell: dict, text: str):
    put(repo, "hip-linux", {"cells": {"must-have": done(), "gpu-cross-check": cell}})
    assert any(text in p for p in problems(repo))


def test_valid_cells_pass(repo: Path):
    cells = {
        "must-have": {"state": "not-useful", "reason": "the platform has no such path"},
        "gpu-cross-check": {"state": "in-work", "ref": "#99"},
    }
    put(repo, "hip-linux", {"cells": cells})
    model_status_render_write(repo)
    assert problems(repo) == []


def test_derived_standard_cannot_be_typed(repo: Path):
    put(repo, "shared", {"kind": "text", "platforms": ["hip-linux"], "cells": {"model-record": done()}})
    assert any("is derived, do not type it" in p for p in problems(repo))


def test_cells_that_do_not_apply_or_do_not_exist_block(repo: Path):
    put(repo, "hip-linux", {"cells": {"must-have": done(), "experts": done(), "nope": done(), "cpu-reference": done()}})
    found = problems(repo)
    assert any("'experts' does not apply" in p for p in found)
    assert any("'nope' is no platform standard" in p for p in found)
    assert any("'cpu-reference' is no platform standard" in p for p in found)


def test_feature_and_moe_make_standards_apply(repo: Path):
    put(repo, "shared", {"kind": "text", "moe": True, "features": ["vision"], "platforms": ["hip-linux"]})
    put(repo, "hip-linux", {"cells": {"must-have": done(), "experts": done(), "images": done()}})
    model_status_render_write(repo)
    assert problems(repo) == []


def test_mac_offer_needs_metal(repo: Path):
    offer = json.loads((repo / "data/modeldb/offer.json").read_text())
    offer["offers"].append({"task": "coding", "hw_class": "mac-32gb", "alternative": MODEL})
    write_json(repo / "data/modeldb/offer.json", offer)
    assert any("mac-32gb but no platform of that kind" in p for p in problems(repo))


def test_overview_must_be_current(repo: Path):
    (repo / model_status_render.OVERVIEW).write_text("old\n", encoding="utf-8")
    assert any("is not current" in p for p in problems(repo))


def test_model_table_shows_states(repo: Path):
    put(repo, "hip-linux", {"cells": {"must-have": done(), "gpu-cross-check": {"state": "in-work", "ref": "#99"}}})
    offer, catalog, records = model_status_render.load_inputs(repo)
    table = model_status_render.model_table(repo, MODEL, offer, catalog, records)
    assert "| `gpu-cross-check` | - | in work #99 |" in table
    assert "| `model-record` | done |" in table


def test_repo_without_standards_has_not_adopted_the_status(tmp_path: Path, synth_repo: Path):  # noqa: F811
    assert problems(synth_repo) == []  # no standards.json: nothing to check


def test_shipped_standards_are_well_formed():
    data = model_status.load_standards(ROOT)
    ids = [s["id"] for s in data["standards"]]
    assert len(ids) == len(set(ids))
    for s in data["standards"]:
        assert s["scope"] in ("shared", "platform")
        assert s["level"] in ("block", "report")
        assert s["text"].endswith(".") and s["verify"]
        assert set(s.get("kinds", model_status.KINDS)) <= set(model_status.KINDS)


def test_missing_unproven_and_unknown_are_counted_apart(repo: Path):
    put(repo, "hip-linux", {"cells": {"must-have": done(), "gpu-cross-check": {"state": "missing", "ref": "#1638"}}})
    put(repo, "shared", {"kind": "text", "platforms": ["hip-linux"], "cells": {"cpu-reference": {"state": "unproven"}}})
    model_status_render_write(repo)
    assert problems(repo) == []
    offer, catalog, records = model_status_render.load_inputs(repo)
    lines = model_status.gap_lines(repo, MODEL, offer, catalog, records)
    counts = model_status.state_counts(lines)
    assert counts == {"missing": 1, "unproven": 1, "unknown": 0, "in-work": 0}
    assert model_status.counts_text(counts) == "1 missing, 1 unproven, 0 unknown, 0 in work"
    table = model_status_render.model_table(repo, MODEL, offer, catalog, records)
    assert "| `gpu-cross-check` | - | missing #1638 |" in table
    assert "| `cpu-reference` | unproven | - |" in table


def test_the_old_open_state_is_gone(repo: Path):
    put(repo, "hip-linux", {"cells": {"must-have": done(), "gpu-cross-check": {"state": "open"}}})
    assert any("needs a state" in p for p in problems(repo))


def test_overview_stays_readable_with_30_models_and_6_platforms(tmp_path: Path):
    """Synthetic data, never committed: the overview has one row per model and a fixed number of columns."""
    platforms = ["hip-linux", "hip-windows", "cuda-linux", "cuda-windows", "metal", "cpu"]
    offer = {"models": {}, "offers": []}
    for i in range(30):
        mid = f"synthetic-model-{i:02d}-iq3_s"
        offer["models"][mid] = {"modeldb": mid, "tasks": ["coding"], "listed": True}
        write_json(
            tmp_path / f"data/modeldb/status/{mid}/shared.json",
            {"kind": "text", "moe": True, "features": ["vision"], "platforms": platforms},
        )
        for p in platforms:
            write_json(tmp_path / f"data/modeldb/status/{mid}/{p}.json", {"cells": {}})
    write_json(tmp_path / "data/modeldb/standards.json", json.loads((ROOT / "data/modeldb/standards.json").read_text()))
    text = model_status_render.overview(tmp_path, offer, {}, {})
    rows = [line for line in text.split("## Models")[1].splitlines() if line.startswith("| `synthetic")]
    assert len(rows) == 30
    assert all(r.count("|") == 13 for r in rows)  # model, shared, 6 platforms, 4 state counts
    assert max(len(r) for r in rows) < 150


def test_derive_uses_supplied_root_and_validates_gguf_header(tmp_path: Path):
    import lzma
    import struct

    def make_header(key: bytes, val: bytes) -> bytes:
        return (
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key))
            + key
            + struct.pack("<IQ", 8, len(val))
            + val
        )

    mini_dir = tmp_path / "data/mini-models"
    (mini_dir / "expected").mkdir(parents=True)
    (mini_dir / "expected/cpu.json").write_text(json.dumps({"models": {"m1": {}}}), encoding="utf-8")
    (mini_dir / "m1.header.gguf.xz").write_bytes(lzma.compress(make_header(b"general.architecture", b"customarch")))
    offer = {"models": {"demo": {"modeldb": "demo"}}}
    records = {"demo": {"architecture": {"gguf_arch": "customarch"}}}
    assert model_status.derive("mini-reference", "demo", offer, {}, records, tmp_path) is True
    assert model_status.derive("mini-reference", "demo", offer, {}, records) is False
    assert model_status._gguf_arch(b"BAD!") is None
    assert model_status._gguf_arch(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + b"\xff") is None
    assert model_status._gguf_arch(make_header(b"other.key", b"customarch")) is None
