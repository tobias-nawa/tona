# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""REUSE 3.3 SPDX coverage (REUSE.toml + LICENSES/) and deterministic SPDX 2.3 release SBOM."""

import json
import re
import tomllib

from conftest import ROOT, load_script

sbom_mod = load_script("scripts/release_sbom.py")

SAMPLE_MANIFEST = {
    "schema": 1,
    "product": "tona",
    "version": "1.0.0",
    "seq": 1,
    "commit": "a" * 40,
    "released": "2026-12-06T12:00:00Z",
    "expires": "2027-06-06T12:00:00Z",
    "rocm_lock_sha256": "b" * 64,
    "severity": "normal",
    "changelog": "### Added\n\n- v1.0.0",
    "files": [
        {
            "asset": "macos-arm64-tona",
            "path": "bin/tona",
            "platform": "macos-arm64",
            "size": 1234,
            "sha256": "1" * 64,
            "mode": "0755",
        },
        {
            "asset": "windows-x86_64-tona.exe",
            "path": "bin/tona.exe",
            "platform": "windows-x86_64",
            "size": 2345,
            "sha256": "2" * 64,
            "mode": "0755",
        },
    ],
}


def test_reuse_toml_is_valid_and_all_spdx_licence_files_exist():
    data = tomllib.loads((ROOT / "REUSE.toml").read_text(encoding="utf-8"))
    assert data["version"] == 1
    annotations = data["annotations"]
    assert any(ann.get("path") == "**" and ann.get("SPDX-License-Identifier") == "MIT" for ann in annotations)
    lic_dir = ROOT / "LICENSES"
    for ann in annotations:
        assert ann.get("SPDX-FileCopyrightText"), ann
        expr = ann["SPDX-License-Identifier"]
        for token in re.split(r"\s+(?:AND|OR|WITH)\s+", expr):
            path = lic_dir / f"{token.strip()}.txt"
            assert path.is_file() and path.stat().st_size > 100, f"missing LICENSES/{token}.txt"


def test_release_sbom_generates_deterministic_spdx23(tmp_path):
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(SAMPLE_MANIFEST), encoding="utf-8")
    out1 = tmp_path / "sbom1.spdx.json"
    out2 = tmp_path / "sbom2.spdx.json"
    assert sbom_mod.main(["--manifest", str(manifest_file), "--repo-root", str(ROOT), "--output", str(out1)]) == 0
    assert sbom_mod.main(["--manifest", str(manifest_file), "--repo-root", str(ROOT), "--output", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()

    doc = json.loads(out1.read_text(encoding="utf-8"))
    assert doc["spdxVersion"] == "SPDX-2.3"
    assert doc["dataLicense"] == "CC0-1.0"
    assert doc["SPDXID"] == "SPDXRef-DOCUMENT"
    names = {p["name"] for p in doc["packages"]}
    for required in (
        "tona",
        "macos-arm64-tona",
        "windows-x86_64-tona.exe",
        "cpp-httplib",
        "nlohmann/json",
        "stb_image",
        "stb_vorbis",
        "dr_mp3",
        "dr_flac",
        "FTXUI",
        "OpenSSL",
        "JetBrains Mono",
        "IBM Plex Sans",
        "NVIDIA CUDA Runtime (cudart_static)",
        "LLVM OpenMP Runtime (libomp)",
        "transcribe.cpp",
        "go-stdlib",
        "modernc.org/sqlite",
        "modernc.org/libc",
    ):
        assert required in names, f"missing SBOM package {required!r}"
    ids = {p["SPDXID"] for p in doc["packages"]}
    assert len(ids) == len(doc["packages"])
    for rel in doc["relationships"]:
        assert rel["relatedSpdxElement"] in ids
