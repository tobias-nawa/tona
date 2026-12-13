# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/release_manifest.py: the manifest it writes is what tona's strict parser reads (schema 1)."""

import json
import os
from pathlib import Path

import pytest
from conftest import ROOT, load_script

rm = load_script("scripts/release_manifest.py")
GOLDEN = ROOT / "engine/update/tests/data/created-manifest.json"
LINUX, MACOS = "linux-x86_64-hip", "macos-arm64"
ASSETS = {
    "tona-server": (b"server binary\n", "bin/tona-server", "0755", LINUX),
    "tona": (b"client binary\n", "bin/tona", "0755", LINUX),
    "rocm-888888888888-libhip.so.7": (b"runtime library\n", "runtime/libhip.so.7", "0644", LINUX),
    "macos-arm64-tona-server": (b"mac server binary\n", "bin/tona-server", "0755", MACOS),
    "macos-arm64-tona": (b"mac client binary\n", "bin/tona", "0755", MACOS),
    "macos-arm64-tona.metallib": (b"kernels\n", "bin/tona.metallib", "0644", MACOS),
}
# Fixed inputs: the golden file must not change from run to run
EPOCH = "1793836800"  # 2026-11-05T00:00:00Z
COMMIT = "c" * 40
LOCK = "8" * 64


def make_assets(directory: Path) -> list[str]:
    specs = []
    for asset, (content, path, mode, platform) in ASSETS.items():
        (directory / asset).write_bytes(content)
        specs += ["--file", f"{asset}:{path}:{mode}:{platform}"]
    return specs


def create_args(
    directory: Path, output: Path, specs: list[str], *, runtime_locks: list[str] | None = None, **override
) -> list[str]:
    values = {"version": "0.3.0", "seq": "3", "expires-days": "180", "severity": "normal", "changelog": "Test release."}
    values.update(override)
    args = [
        "create",
        "--dir",
        str(directory),
        "--output",
        str(output),
        "--source-date-epoch",
        EPOCH,
        "--commit",
        COMMIT,
    ]
    for lock in [f"{LINUX}={LOCK}"] if runtime_locks is None else runtime_locks:
        args += ["--runtime-lock", lock]
    for key, value in values.items():
        args += [f"--{key}", value]
    return args + specs


def run(argv: list[str]) -> None:
    args = rm.build_parser().parse_args(argv)
    args.run(args)


@pytest.fixture
def created(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    specs = make_assets(assets)
    out = tmp_path / "manifest.json"
    run(create_args(assets, out, specs))
    return assets, out, specs


def test_create_writes_schema_one(created):
    _, out, _ = created
    manifest = json.loads(out.read_text())
    assert list(manifest) == [
        "schema", "product", "version", "seq", "released", "expires", "commit",
        "runtime_locks", "severity", "changelog", "files",
    ]  # fmt: skip
    assert manifest["schema"] == 1 and manifest["product"] == "tona"
    assert manifest["runtime_locks"] == {LINUX: LOCK}
    assert manifest["released"] == "2026-11-05T00:00:00Z" and manifest["expires"] == "2027-05-04T00:00:00Z"
    order = [(f["platform"], f["path"]) for f in manifest["files"]]
    assert order == sorted(order)
    for entry in manifest["files"]:
        content = ASSETS[entry["asset"]][0]
        assert entry["size"] == len(content) and entry["sha256"] == rm.sha256_of(out.parent / "assets" / entry["asset"])
        assert set(entry) == {"asset", "path", "platform", "size", "sha256", "mode"}


def test_matches_the_file_the_cpp_parser_reads(created):
    # engine/update/tests/test_update_manifest.cpp parses this very file; if the writer changes, regenerate it
    assert created[1].read_text() == GOLDEN.read_text()


@pytest.mark.parametrize(
    "spec",
    [
        "a:bin/x:0755",  # missing platform
        "a:bin/x:0755:linux-x86_64-hip:extra",
        "a:bin/x:0755:../evil",  # path traversal in platform
        "a:bin/x:0755:UPPER",  # uppercase platform
        "a:bin/x:0755:-leading",
        "a:bin/x:0755:trailing-",
        f"a:bin/x:0755:{'a' * 49}",
        "a:bin/sub/x:0755:any",  # three segments
        "a:x:0755:any",  # one segment
        "a:etc/x:0755:any",  # unknown area
        "a:bin/..:0755:any",
        "a:bin/.:0755:any",
        "a:/bin/x:0755:any",
        "a:bin/x y:0755:any",
        "a b:bin/x:0755:any",
        "a:bin/x:4755:any",
        "a:bin/x:0777:any",
    ],
)
def test_bad_file_specs(spec):
    with pytest.raises(rm.ManifestError):
        rm.parse_file_spec(spec)


def test_missing_and_symlinked_assets(tmp_path):
    (tmp_path / "real").write_bytes(b"x")
    os.symlink(tmp_path / "real", tmp_path / "link")
    with pytest.raises(rm.ManifestError):
        rm.file_entry(tmp_path, "nothing", "bin/x", "0755", "any")
    with pytest.raises(rm.ManifestError):
        rm.file_entry(tmp_path, "link", "bin/x", "0755", "any")
    assert rm.file_entry(tmp_path, "real", "bin/x", "0755", "any")["size"] == 1


@pytest.mark.parametrize(
    "override",
    [{"version": "1.2"}, {"version": "1.2.3-rc1"}, {"version": "../1.0.0"}, {"seq": "0"}, {"severity": "critical"}],
)
def test_create_refuses_bad_fields(tmp_path, override):
    assets = tmp_path / "assets"
    assets.mkdir()
    specs = make_assets(assets)
    out = tmp_path / "m.json"
    with pytest.raises((rm.ManifestError, SystemExit)):
        run(create_args(assets, out, specs, **override))
    assert not out.exists()


def valid_manifest(created):
    return json.loads(created[1].read_text())


def many_files(manifest: dict) -> list[dict]:
    return [dict(manifest["files"][0], path=f"bin/{i}", asset=f"a{i}") for i in range(257)]


def test_validate_limits(created):
    base = valid_manifest(created)
    rm.validate(base)
    cases = {
        "no files": lambda m: m.update(files=[]),
        "too many files": lambda m: m.update(files=many_files(m)),
        "duplicate path": lambda m: m["files"][1].update(path=m["files"][0]["path"]),
        "any and platform share a path": lambda m: m["files"][3].update(platform="any"),
        "invalid platform traversal": lambda m: m["files"][0].update(platform="../evil"),
        "invalid platform upper": lambda m: m["files"][0].update(platform="UPPER"),
        "bad sha256": lambda m: m["files"][0].update(sha256="not-a-sha256"),
        "missing runtime lock": lambda m: m.update(runtime_locks={}),
        "bad runtime lock hex": lambda m: m.update(runtime_locks={LINUX: "F" * 64}),
        "platform without a server": lambda m: m["files"][4].update(path="bin/other"),
        "duplicate asset": lambda m: m["files"][1].update(asset=m["files"][0]["asset"]),
        "over 4 GiB": lambda m: m["files"][0].update(size=5 << 30),
        "over 1 MiB": lambda m: m.update(ext={"pad": "x" * (1 << 20)}),
    }
    for name, edit in cases.items():
        broken = json.loads(json.dumps(base))
        edit(broken)
        with pytest.raises(rm.ManifestError):
            rm.validate(broken)
        assert name

    # 6 platforms at 1 GiB each (> 4 GiB globally, < 4 GiB per platform) validate cleanly.
    multi = json.loads(json.dumps(base))
    multi["runtime_locks"] = {}
    multi["files"] = [
        {
            "asset": f"{plat}-srv",
            "path": "bin/tona-server.exe" if plat.startswith("windows-") else "bin/tona-server",
            "platform": plat,
            "size": 1 << 30,
            "sha256": "a" * 64,
            "mode": "0755",
        }
        for plat in rm.PLATFORMS
        if plat != "any"
    ]
    rm.validate(multi)
    multi["files"].append(dict(multi["files"][0], asset="extra", path="bin/extra", size=(3 << 30) + 1))
    with pytest.raises(rm.ManifestError, match="4 GiB"):
        rm.validate(multi)


@pytest.mark.parametrize(
    ("changelog", "match"),
    [
        ("line1\r\nline2", "control character"),
        ("bad\x1b[31mred", "control character"),
        ("null\x00byte", "control character"),
        ("del\x7fchar", "control character"),
        ("x" * 16385, "16384"),
        ("é" * 8193, "16384"),
        (123, "string"),
    ],
)
def test_validate_rejects_invalid_changelog(created, changelog, match):
    manifest = valid_manifest(created)
    manifest["changelog"] = changelog
    with pytest.raises(rm.ManifestError, match=match):
        rm.validate(manifest)


def test_validate_accepts_max_length_lf_utf8_changelog(created):
    manifest = valid_manifest(created)
    manifest["changelog"] = "é" * 8191 + "a\n"
    assert len(manifest["changelog"].encode("utf-8")) == 16384
    rm.validate(manifest)


def reseal(assets: Path, draft: Path, out: Path, seq: int, *extra: str) -> None:
    flags = ["--dir", str(assets), "--manifest", str(draft), "--output", str(out), "--seq", str(seq)]
    run(["reseal", *flags, "--expires-days", "30", *extra])


def test_reseal_checks_every_file(created, tmp_path):
    assets, draft, _ = created
    out = tmp_path / "sealed.json"
    reseal(assets, draft, out, 7, "--severity", "security")
    sealed = json.loads(out.read_text())
    assert sealed["seq"] == 7 and sealed["severity"] == "security"
    assert sealed["files"] == valid_manifest(created)["files"]
    assert sealed["released"] < sealed["expires"]
    (assets / "tona").write_bytes(b"swapped after the build\n")
    with pytest.raises(rm.ManifestError, match="tona"):
        reseal(assets, draft, out, 8)
    (assets / "tona").unlink()
    with pytest.raises(rm.ManifestError):
        reseal(assets, draft, out, 8)


def test_get_and_main(created, capsys, monkeypatch):
    _, out, _ = created
    monkeypatch.setattr("sys.argv", ["release_manifest.py", "get", "--manifest", str(out), "version"])
    assert rm.main() == 0
    assert capsys.readouterr().out.strip() == "0.3.0"
    monkeypatch.setattr("sys.argv", ["release_manifest.py", "get", "--manifest", str(out), "nothing"])
    assert rm.main() == 1
    assert "release_manifest:" in capsys.readouterr().err


def part(tmp_path: Path, name: str, platform: str, **override) -> Path:
    """The manifest one platform's build writes: only its own assets, the same header."""
    assets = tmp_path / name
    assets.mkdir()
    specs = []
    for asset, (content, path, mode, plat) in ASSETS.items():
        if plat == platform:
            (assets / asset).write_bytes(content)
            specs += ["--file", f"{asset}:{path}:{mode}:{plat}"]
    out = tmp_path / f"{name}.json"
    locks = [f"{LINUX}={LOCK}"] if platform == LINUX else []
    run(create_args(assets, out, specs, runtime_locks=locks, **override))
    return out


def test_merge_joins_the_platform_builds(tmp_path):
    linux, mac = part(tmp_path, "linux", LINUX), part(tmp_path, "mac", MACOS)
    assert json.loads(mac.read_text())["runtime_locks"] == {}
    merged = tmp_path / "merged.json"
    run(["merge", "--output", str(merged), "--manifest", str(linux), "--manifest", str(mac)])
    manifest = json.loads(merged.read_text())
    assert {f["platform"] for f in manifest["files"]} == {LINUX, MACOS}
    assert manifest["runtime_locks"] == {LINUX: LOCK}
    assert len(manifest["files"]) == len(ASSETS)
    rm.validate(manifest)


def test_merge_refuses_conflicting_runtime_locks(tmp_path):
    linux = part(tmp_path, "linux", LINUX)
    mac = part(tmp_path, "mac", MACOS)
    mac_data = json.loads(mac.read_text())
    mac_data["runtime_locks"] = {LINUX: "9" * 64}
    mac.write_text(json.dumps(mac_data))
    with pytest.raises(rm.ManifestError, match="runtime_locks"):
        run(["merge", "--output", str(tmp_path / "m.json"), "--manifest", str(linux), "--manifest", str(mac)])


def test_merge_refuses_builds_that_disagree(tmp_path):
    linux = part(tmp_path, "linux", LINUX)
    mac = part(tmp_path, "mac", MACOS, version="0.3.1")
    with pytest.raises(rm.ManifestError, match="version"):
        run(["merge", "--output", str(tmp_path / "m.json"), "--manifest", str(linux), "--manifest", str(mac)])
    assert not (tmp_path / "m.json").exists()


WINDOWS = "windows-x86_64-cuda"
WINDOWS_HIP = "windows-x86_64-hip"
LINUX_CUDA = "linux-x86_64-cuda"


def linux_cuda_part(root: Path, server_path: str = "bin/tona-server") -> Path:
    assets = root / "linux-cuda"
    assets.mkdir()
    files = {"linux-x86_64-cuda-tona-server": server_path, "linux-x86_64-cuda-tona": "bin/tona"}
    specs = []
    for asset, path in files.items():
        (assets / asset).write_bytes(asset.encode())
        specs += ["--file", f"{asset}:{path}:0755:{LINUX_CUDA}"]
    out = root / "linux-cuda.json"
    run(create_args(assets, out, specs))
    return out


def windows_part(root: Path, server_path: str = "bin/tona-server.exe") -> Path:
    assets = root / "win"
    assets.mkdir()
    files = {"win-tona-server.exe": server_path, "win-tona.exe": "bin/tona.exe"}
    specs = []
    for asset, path in files.items():
        (assets / asset).write_bytes(asset.encode())
        specs += ["--file", f"{asset}:{path}:0755:{WINDOWS}"]
    out = root / "win.json"
    run(create_args(assets, out, specs))
    return out


def test_linux_cuda_build_is_a_platform_with_unix_server(tmp_path):
    manifest = json.loads(linux_cuda_part(tmp_path).read_text())
    assert {f["platform"] for f in manifest["files"]} == {LINUX_CUDA}


def test_linux_cuda_build_without_server_is_refused(tmp_path):
    with pytest.raises(rm.ManifestError, match=r"has no bin/tona-server"):
        linux_cuda_part(tmp_path, server_path="bin/tona-server.exe")


def test_windows_build_is_a_platform_with_an_exe_server(tmp_path):
    manifest = json.loads(windows_part(tmp_path).read_text())
    assert {f["platform"] for f in manifest["files"]} == {WINDOWS}


def test_windows_build_without_the_exe_server_is_refused(tmp_path):
    with pytest.raises(rm.ManifestError, match=r"has no bin/tona-server\.exe"):
        windows_part(tmp_path, server_path="bin/tona-server")


def windows_hip_part(root: Path, server_path: str = "bin/tona-server.exe") -> Path:
    assets = root / "win-hip"
    assets.mkdir()
    files = {"win-hip-tona-server.exe": server_path, "win-hip-tona.exe": "bin/tona.exe"}
    specs = []
    for asset, path in files.items():
        (assets / asset).write_bytes(asset.encode())
        specs += ["--file", f"{asset}:{path}:0755:{WINDOWS_HIP}"]
    out = root / "win-hip.json"
    run(create_args(assets, out, specs))
    return out


def test_merge_joins_all_four_platforms(tmp_path):
    parts = [
        part(tmp_path, "linux", LINUX),
        linux_cuda_part(tmp_path),
        part(tmp_path, "mac", MACOS),
        windows_part(tmp_path),
        windows_hip_part(tmp_path),
    ]
    merged = tmp_path / "merged.json"
    run(["merge", "--output", str(merged), *[a for p in parts for a in ("--manifest", str(p))]])
    manifest = json.loads(merged.read_text())
    assert {f["platform"] for f in manifest["files"]} == {LINUX, LINUX_CUDA, MACOS, WINDOWS, WINDOWS_HIP}
    rm.validate(manifest)


def test_windows_release_names_its_server_with_the_extension(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in (
        "cpu-server.exe",
        "cpu-tona.exe",
        "cuda-server.exe",
        "cuda-tona.exe",
        "hip-server.exe",
        "hip-tona.exe",
    ):
        (assets / name).write_bytes(f"windows {name}\n".encode())
    ok = [
        "--file",
        "cpu-server.exe:bin/tona-server.exe:0755:windows-x86_64",
        "--file",
        "cpu-tona.exe:bin/tona.exe:0755:windows-x86_64",
        "--file",
        "cuda-server.exe:bin/tona-server.exe:0755:windows-x86_64-cuda",
        "--file",
        "cuda-tona.exe:bin/tona.exe:0755:windows-x86_64-cuda",
        "--file",
        "hip-server.exe:bin/tona-server.exe:0755:windows-x86_64-hip",
        "--file",
        "hip-tona.exe:bin/tona.exe:0755:windows-x86_64-hip",
    ]
    out = tmp_path / "manifest.json"
    run(create_args(assets, out, ok))
    assert {f["platform"] for f in json.loads(out.read_text())["files"]} == {
        "windows-x86_64",
        "windows-x86_64-cuda",
        "windows-x86_64-hip",
    }
    for platform in ("windows-x86_64", "windows-x86_64-cuda", "windows-x86_64-hip"):
        wrong = ["--file", f"cpu-server.exe:bin/tona-server:0755:{platform}"]
        with pytest.raises(rm.ManifestError, match=r"bin/tona-server\.exe"):
            run(create_args(assets, out, wrong))


def test_refresh_updates_hashes_and_sizes(created):
    assets, out, _ = created
    target = assets / "tona"
    before = json.loads(out.read_text())
    target.write_bytes(b"signed client binary with authenticode payload\n")
    run(["refresh", "--dir", str(assets), "--manifest", str(out), "--output", str(out)])
    after = json.loads(out.read_text())
    assert [e["asset"] for e in after["files"]] == [e["asset"] for e in before["files"]]
    entry = next(e for e in after["files"] if e["asset"] == "tona")
    assert entry["size"] == target.stat().st_size
    assert entry["sha256"] == rm.sha256_of(target)


def test_forward_compat_v1_1_manifest_with_new_platforms_and_optional_metadata(created, tmp_path):
    assets, out, _ = created
    manifest = json.loads(out.read_text())
    manifest["min_client_version"] = "1.1.0"
    manifest["ext"] = {"rollout_pct": 25}
    manifest["runtime_locks"]["linux-x86_64-vulkan"] = "9" * 64
    for asset, path, plat in (
        ("vk-server", "bin/tona-server", "linux-x86_64-vulkan"),
        ("vk-rt", "runtime/libvk.so", "linux-x86_64-vulkan"),
        ("arm-server", "bin/tona-server", "linux-arm64"),
    ):
        (assets / asset).write_bytes(asset.encode())
        manifest["files"].append(
            rm.file_entry(assets, asset, path, "0755" if path.startswith("bin/") else "0644", plat)
        )
    rm.validate(manifest)
    v11 = tmp_path / "v11.json"
    v11.write_text(json.dumps(manifest))
    sealed = tmp_path / "v11-sealed.json"
    reseal(assets, v11, sealed, 9)
    sealed_doc = json.loads(sealed.read_text())
    assert sealed_doc["min_client_version"] == "1.1.0"
    assert {"linux-x86_64-vulkan", "linux-arm64"} <= {f["platform"] for f in sealed_doc["files"]}
    # Duplicate keys are rejected on read
    dup = tmp_path / "dup.json"
    dup.write_text('{"schema": 1, "schema": 1}')
    with pytest.raises(rm.ManifestError, match="duplicate key"):
        rm.load_json_no_duplicates(dup.read_text())


def test_field_and_write_emit_utf8_lf_bytes(created, monkeypatch):
    import io
    import sys

    _, out, _ = created
    assert b"\r" not in out.read_bytes()
    raw_out = io.BytesIO()
    fake_stdout = io.TextIOWrapper(raw_out, encoding="cp1252", newline="\r\n")
    monkeypatch.setattr(sys, "stdout", fake_stdout)
    rm.field(str(out), "version")
    assert raw_out.getvalue() == b"0.3.0\n"
