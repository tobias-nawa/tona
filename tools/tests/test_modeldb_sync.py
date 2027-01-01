# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import json
from pathlib import Path

import modeldb_sync
import pytest
from conftest import ROOT

REV_A = "a" * 40
REV_B = "b" * 40
SHA_A = "1" * 64
SHA_B = "2" * 64


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_schema(root: Path) -> None:
    src = (ROOT / "data/modeldb/schema.json").read_text(encoding="utf-8")
    dst = root / "data/modeldb/schema.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src, encoding="utf-8")


def base_record(rec_id: str = "demo-model", **overrides) -> dict:
    rec = {
        "id": rec_id,
        "name": "Demo Model",
        "vendor": "DemoLab",
        "tasks": ["coding", "general"],
        "license": {"name": "Apache-2.0", "verified": True},
        "architecture": {"kind": "dense transformer", "gguf_arch": "qwen35"},
        "variants": [{"repo": "demo/Demo-GGUF", "revision": REV_A, "format": "GGUF Q4_K_M"}],
        "engine_support": {"tona": "runs"},
        "tona_fit": {"verdict": "offer"},
        "sources": [{"url": "https://example.org/demo", "kind": "primary", "checked": "2026-12-01"}],
        "last_checked": "2026-12-01",
    }
    rec.update(overrides)
    return rec


def base_toml() -> str:
    return (
        "[demo-q4]\n"
        'title = "Demo Q4"\n'
        'kind = "model"\n'
        "tested = true\n"
        'license = "Apache-2.0 (data/modeldb/models/demo-model.json)"\n'
        'repo = "demo/Demo-GGUF"\n'
        f'revision = "{REV_A}"\n'
        'mtp = "demo-mtp"\n'
        "files = [\n"
        f'  {{ path = "demo-Q4.gguf", size = 1024, sha256 = "{SHA_A}" }},\n'
        "]\n\n"
        "[demo-mtp]\n"
        'title = "Demo MTP"\n'
        'kind = "drafter"\n'
        "tested = true\n"
        'license = "Apache-2.0 (data/modeldb/models/demo-model.json)"\n'
        'repo = "demo/Demo-GGUF"\n'
        f'revision = "{REV_A}"\n'
        "files = [\n"
        f'  {{ path = "demo-mtp.gguf", size = 256, sha256 = "{SHA_B}" }},\n'
        "]\n"
    )


def base_offer() -> dict:
    return {
        "offers": [{"task": "coding", "hw_class": "pc-16gb-vram-64gb-ram", "recommended": "demo-q4"}],
        "models": {
            "demo-q4": {
                "modeldb": "demo-model",
                "tasks": ["coding", "knowledge"],
                "listed": True,
            }
        },
    }


@pytest.fixture
def synth_repo(tmp_path: Path) -> Path:
    write_schema(tmp_path)
    (tmp_path / "toolchain").mkdir(parents=True, exist_ok=True)
    (tmp_path / "toolchain/models.toml").write_text(base_toml(), encoding="utf-8")
    write_json(tmp_path / "data/modeldb/models/demo-model.json", base_record())
    write_json(tmp_path / "data/modeldb/offer.json", base_offer())
    return tmp_path


def test_shipped_repo_passes_modeldb_sync():
    assert modeldb_sync.check(ROOT) == []


def test_synthetic_valid_repo_passes(synth_repo: Path):
    assert modeldb_sync.check(synth_repo) == []


def test_detects_record_id_filename_mismatch_and_unknown_task(synth_repo: Path):
    rec = base_record(rec_id="wrong-id", tasks=["coding", "invented-task"])
    write_json(synth_repo / "data/modeldb/models/demo-model.json", rec)
    problems = modeldb_sync.check(synth_repo)
    assert any("does not match filename stem" in p for p in problems)
    assert any("unknown task 'invented-task'" in p for p in problems)


def test_detects_missing_architecture_kind(synth_repo: Path):
    rec = base_record(architecture={"kind": ""})
    write_json(synth_repo / "data/modeldb/models/demo-model.json", rec)
    problems = modeldb_sync.check(synth_repo)
    assert any("architecture.kind must be a non-empty string" in p for p in problems)


def test_detects_bad_sha256_and_revision_in_models_toml(synth_repo: Path):
    broken = base_toml().replace(REV_A, "not-a-sha", 1).replace(SHA_A, "1234", 1)
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("40-char lowercase hex SHA" in p for p in problems)
    assert any("64 lowercase hex characters" in p for p in problems)


def test_detects_broken_and_orphaned_drafter(synth_repo: Path):
    broken = base_toml().replace('mtp = "demo-mtp"', 'mtp = "missing-drafter"')
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("mtp reference 'missing-drafter'" in p for p in problems)
    assert any("orphaned drafter" in p and "demo-mtp" in p for p in problems)


def test_detects_variant_revision_drift_between_toml_and_modeldb(synth_repo: Path):
    rec = base_record(variants=[{"repo": "demo/Demo-GGUF", "revision": REV_B, "format": "GGUF Q4_K_M"}])
    write_json(synth_repo / "data/modeldb/models/demo-model.json", rec)
    problems = modeldb_sync.check(synth_repo)
    assert any("revision drift" in p for p in problems)


def test_detects_offer_task_mismatch_with_modeldb(synth_repo: Path):
    offer = base_offer()
    offer["models"]["demo-q4"]["tasks"] = ["transcription"]
    write_json(synth_repo / "data/modeldb/offer.json", offer)
    problems = modeldb_sync.check(synth_repo)
    assert any("offer task 'transcription' has no matching task" in p for p in problems)


def test_detects_untested_or_unpublished_listed_model(synth_repo: Path):
    broken = (
        base_toml()
        .replace("tested = true", "tested = false", 1)
        .replace('repo = "demo/Demo-GGUF"', 'repo = "UNPUBLISHED"', 1)
    )
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("must have tested = true" in p for p in problems)
    assert any("cannot have repo = UNPUBLISHED" in p for p in problems)


def test_detects_non_running_or_non_offer_linked_record(synth_repo: Path):
    rec = base_record(engine_support={"tona": "planned"}, tona_fit={"verdict": "watch"})
    write_json(synth_repo / "data/modeldb/models/demo-model.json", rec)
    problems = modeldb_sync.check(synth_repo)
    assert any("engine_support.tona='planned'" in p for p in problems)
    assert any("tona_fit.verdict='watch'" in p for p in problems)


def test_detects_orphaned_running_modeldb_record(synth_repo: Path):
    write_json(synth_repo / "data/modeldb/models/stray-model.json", base_record(rec_id="stray-model"))
    problems = modeldb_sync.check(synth_repo)
    assert any("stray-model.json" in p and "engine_support.tona is 'runs'" in p for p in problems)


def test_detects_mismatched_modeldb_citation_in_toml(synth_repo: Path):
    write_json(
        synth_repo / "data/modeldb/models/other-model.json",
        base_record(rec_id="other-model", engine_support={"tona": "none"}),
    )
    broken = base_toml().replace("data/modeldb/models/demo-model.json", "data/modeldb/models/other-model.json", 1)
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("cites modeldb 'other-model', but offer.json points to 'demo-model'" in p for p in problems)


def test_handles_non_string_file_path_without_crashing(synth_repo: Path):
    broken = base_toml().replace('path = "demo-Q4.gguf"', "path = 123", 1)
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("files[0]: path must be a non-empty string" in p for p in problems)


def test_handles_non_dict_catalog_entry_and_variant_without_crashing(synth_repo: Path):
    (synth_repo / "toolchain/models.toml").write_text('demo-q4 = "not-a-table"\n', encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("models.toml/demo-q4: entry must be a table" in p for p in problems)
    assert any("is missing from toolchain/models.toml" in p for p in problems)

    (synth_repo / "toolchain/models.toml").write_text(base_toml(), encoding="utf-8")
    rec = base_record(variants=["not-an-object"])
    write_json(synth_repo / "data/modeldb/models/demo-model.json", rec)
    problems = modeldb_sync.check(synth_repo)
    assert any("variant entry in modeldb 'demo-model' must be an object" in p for p in problems)


def test_detects_per_file_unpublished_repo_override_on_listed_model(synth_repo: Path):
    broken = base_toml().replace(
        f'{{ path = "demo-Q4.gguf", size = 1024, sha256 = "{SHA_A}" }}',
        f'{{ path = "demo-Q4.gguf", size = 1024, sha256 = "{SHA_A}", repo = "UNPUBLISHED" }}',
        1,
    )
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("files[0].repo = UNPUBLISHED" in p for p in problems)


def with_fit(root: Path, fit: dict) -> list[str]:
    """The synthetic repo with a Q4_K_M file of 1,024 bytes and one hardware_fit entry."""
    toml = (root / "toolchain/models.toml").read_text(encoding="utf-8")
    (root / "toolchain/models.toml").write_text(toml.replace("demo-Q4.gguf", "demo-Q4_K_M.gguf"), encoding="utf-8")
    write_json(root / "data/modeldb/models/demo-model.json", base_record(hardware_fit={"pc-16gb": fit}))
    return modeldb_sync.check(root)


def test_hardware_fit_of_the_offered_file_passes(synth_repo: Path):
    fit = {"fits": "yes", "variant": "GGUF Q4_K_M + MTP", "basis": "estimate", "notes": "0.000001024 GB file"}
    assert with_fit(synth_repo, fit) == []


def test_detects_hardware_fit_of_another_quantization(synth_repo: Path):
    fit = {"fits": "yes", "variant": "community GGUF Q8_0", "basis": "estimate"}
    assert any("variant" in p and "Q8_0" in p for p in with_fit(synth_repo, fit))


def test_detects_hardware_fit_size_of_another_file(synth_repo: Path):
    fit = {"fits": "yes", "variant": "GGUF Q4_K_M", "basis": "estimate", "notes": "49.76 GB file against 9.6 GB VRAM"}
    assert any("49.76 GB" in p for p in with_fit(synth_repo, fit))


def test_hardware_fit_may_name_another_catalog_entry_by_its_id(synth_repo: Path):
    toml = (synth_repo / "toolchain/models.toml").read_text(encoding="utf-8")
    other = toml.split("[demo-mtp]")[0].replace("[demo-q4]", "[demo-cut]").replace("demo-Q4.gguf", "demo-Q6_K.gguf")
    (synth_repo / "toolchain/models.toml").write_text(toml + "\n" + other.replace('mtp = "demo-mtp"\n', ""))
    fit = {"fits": "yes", "variant": "demo-cut (Q6_K)", "basis": "measured"}
    assert with_fit(synth_repo, fit) == []


def test_mmproj_reference_and_orphan_checks(synth_repo: Path):
    mmproj = (
        '\n[demo-mmproj]\ntitle = "Demo Vision"\nkind = "mmproj"\ntested = true\n'
        'license = "Apache-2.0 (data/modeldb/models/demo-model.json)"\n'
        f'repo = "demo/Demo-GGUF"\nrevision = "{REV_A}"\n'
        f'files = [\n  {{ path = "mmproj-demo.gguf", size = 128, sha256 = "{SHA_B}" }},\n]\n'
    )
    ok = base_toml().replace('mtp = "demo-mtp"\n', 'mtp = "demo-mtp"\nmmproj = "demo-mmproj"\n') + mmproj
    (synth_repo / "toolchain/models.toml").write_text(ok, encoding="utf-8")
    assert modeldb_sync.check(synth_repo) == []

    broken = ok.replace('mmproj = "demo-mmproj"', 'mmproj = "missing-mmproj"')
    (synth_repo / "toolchain/models.toml").write_text(broken, encoding="utf-8")
    problems = modeldb_sync.check(synth_repo)
    assert any("mmproj reference 'missing-mmproj'" in p for p in problems)
    assert any("orphaned mmproj" in p and "demo-mmproj" in p for p in problems)
