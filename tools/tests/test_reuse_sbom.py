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
    "runtime_locks": {"linux-x86_64-hip": "b" * 64},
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
        "libopus",
        "OpenSSL",
        "JetBrains Mono",
        "IBM Plex Sans",
        "NVIDIA CUDA Runtime (cudart_static)",
        "LLVM OpenMP Runtime (libomp)",
        "LLVM OpenMP Runtime (libomp, Windows HIP)",
        "PDFium",
        "go-stdlib",
        "github.com/gen2brain/gav1d",
        "github.com/mattn/go-isatty",
        "github.com/ncruces/go-strftime",
        "modernc.org/sqlite",
        "modernc.org/libc",
    ):
        assert required in names, f"missing SBOM package {required!r}"
    go_mod = (ROOT / "app/go.mod").read_text(encoding="utf-8")
    for mod, _ver in sbom_mod.GO_REQ_RE.findall(go_mod):
        assert mod in names, f"app/go.mod module {mod!r} missing from desktop SBOM"
    for excluded in (
        "transcribe.cpp",
        "junit:junit",
        "org.robolectric:robolectric",
        "com.squareup.okhttp3:okhttp",
        "com.google.zxing:core",
        "androidx.compose:compose-bom",
    ):
        assert excluded not in names, f"unexpected package {excluded!r} in desktop SBOM"
    ids = {p["SPDXID"] for p in doc["packages"]}
    assert len(ids) == len(doc["packages"])
    for rel in doc["relationships"]:
        assert rel["relatedSpdxElement"] in ids


def test_release_sbom_records_standalone_android_apk_checksum(tmp_path):
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(SAMPLE_MANIFEST), encoding="utf-8")
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    apk_path = assets_dir / "tona-android-1.0.0.apk"
    apk_path.write_bytes(b"PK\x03\x04android-apk-bytes")
    out = tmp_path / "sbom.spdx.json"
    assert (
        sbom_mod.main(
            [
                "--manifest",
                str(manifest_file),
                "--repo-root",
                str(ROOT),
                "--assets-dir",
                str(assets_dir),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    apk_pkg = next(p for p in doc["packages"] if p["name"] == "tona-android-1.0.0.apk")
    assert apk_pkg["checksums"] == [{"algorithm": "SHA256", "checksumValue": sbom_mod.sha256_of(apk_path)}]
    assert {
        "spdxElementId": "SPDXRef-Tona-Release",
        "relationshipType": "CONTAINS",
        "relatedSpdxElement": apk_pkg["SPDXID"],
    } in doc["relationships"]


def test_release_sbom_generates_deterministic_mobile_spdx23(tmp_path):
    assets_dir = tmp_path / "mobile-assets"
    assets_dir.mkdir()
    apk_path = assets_dir / "tona-1.0.0-android-universal.apk"
    apk_path.write_bytes(b"PK\x03\x04signed-universal-apk")
    out1 = tmp_path / "mobile1.spdx.json"
    out2 = tmp_path / "mobile2.spdx.json"
    argv = [
        "--mobile",
        "--version",
        "1.0.0",
        "--commit",
        "c" * 40,
        "--created",
        "2026-12-10T12:00:00Z",
        "--repo-root",
        str(ROOT),
        "--assets-dir",
        str(assets_dir),
    ]
    assert sbom_mod.main([*argv, "--output", str(out1)]) == 0
    assert sbom_mod.main([*argv, "--output", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()

    doc = json.loads(out1.read_text(encoding="utf-8"))
    assert doc["spdxVersion"] == "SPDX-2.3"
    assert doc["name"] == "tona-mobile-v1.0.0"
    assert doc["documentNamespace"].endswith("/releases/tag/mobile-v1.0.0/tona-mobile-v1.0.0-sbom.spdx.json")
    names = {p["name"] for p in doc["packages"]}
    assert "tona-mobile" in names
    assert "tona-1.0.0-android-universal.apk" in names
    assert "com.squareup.okhttp3:okhttp" in names
    assert "com.google.zxing:core" in names
    assert "cpp-httplib" not in names
    assert "transcribe.cpp" not in names
    assert "junit:junit" not in names
    apk_pkg = next(p for p in doc["packages"] if p["name"] == "tona-1.0.0-android-universal.apk")
    assert apk_pkg["checksums"] == [{"algorithm": "SHA256", "checksumValue": sbom_mod.sha256_of(apk_path)}]
    assert {
        "spdxElementId": "SPDXRef-Tona-Mobile-Release",
        "relationshipType": "CONTAINS",
        "relatedSpdxElement": apk_pkg["SPDXID"],
    } in doc["relationships"]
