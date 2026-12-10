#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Generate a deterministic SPDX 2.3 JSON SBOM for a Tona release.

    scripts/release_sbom.py --manifest manifest.json --repo-root . --output tona-sbom.spdx.json

Reads exact artifact SHA-256 digests from manifest.json and statically compiled/bundled
dependency versions from app/go.mod, toolchain/go.toml, toolchain/rocm-10.1.lock,
installer/setup.cmake, and engine/third_party/README.md.
"""

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

GO_REQ_RE = re.compile(r"^\s*(?:require\s+)?([a-z0-9][\w.\-]*\.[a-z]{2,}/\S+)\s+(v\S+)", re.MULTILINE)
ROCM_PKG_RE = re.compile(r"^([A-Za-z0-9._-]+)==([A-Za-z0-9._+-]+)")
NOASSERTION = "NOASSERTION"
ANDROID_TEST_LIBS = frozenset(
    {
        "junit",
        "robolectric",
        "kotlinx-coroutines-test",
        "androidx-compose-ui-tooling",
        "androidx-compose-ui-test-junit4",
        "androidx-compose-ui-test-manifest",
    }
)

# Compiled Go modules of ./cmd/tona-app (matches release/licenses/go-app-LICENSES.txt)
GO_MODULE_LICENCES: dict[str, str] = {
    "github.com/dustin/go-humanize": "MIT",
    "github.com/google/uuid": "BSD-3-Clause",
    "github.com/kr/fs": "BSD-3-Clause",
    "github.com/pkg/sftp": "BSD-2-Clause",
    "github.com/remyoudompheng/bigfft": "BSD-3-Clause",
    "golang.org/x/crypto": "BSD-3-Clause",
    "golang.org/x/sys": "BSD-3-Clause",
    "modernc.org/libc": "BSD-3-Clause AND MIT",
    "modernc.org/mathutil": "BSD-3-Clause",
    "modernc.org/memory": "BSD-3-Clause",
    "modernc.org/sqlite": "BSD-3-Clause",
}


def spdx_id(prefix: str, name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9.-]", "-", name)
    return f"SPDXRef-{prefix}-{cleaned}"


def purl_ref(purl: str) -> list[dict[str, str]]:
    return [{"referenceCategory": "PACKAGE-MANAGER", "referenceType": "purl", "referenceLocator": purl}]


def parse_go_packages(repo_root: Path) -> list[dict]:
    pkgs: list[dict] = []
    go_toml = tomllib.loads((repo_root / "toolchain/go.toml").read_text(encoding="utf-8"))
    go_ver = str(go_toml["go"]["version"])
    pkgs.append(
        {
            "SPDXID": spdx_id("dep", f"go-{go_ver}"),
            "name": "go-stdlib",
            "versionInfo": go_ver,
            "downloadLocation": f"https://go.dev/dl/go{go_ver}.src.tar.gz",
            "filesAnalyzed": False,
            "licenseConcluded": "BSD-3-Clause",
            "licenseDeclared": "BSD-3-Clause",
            "externalRefs": purl_ref(f"pkg:golang/stdlib@{go_ver}"),
        }
    )
    go_mod = (repo_root / "app/go.mod").read_text(encoding="utf-8")
    for mod, ver in sorted(set(GO_REQ_RE.findall(go_mod))):
        if mod not in GO_MODULE_LICENCES:
            continue
        lic = GO_MODULE_LICENCES[mod]
        pkgs.append(
            {
                "SPDXID": spdx_id("go", f"{mod}-{ver}"),
                "name": mod,
                "versionInfo": ver,
                "downloadLocation": f"https://proxy.golang.org/{mod}/@v/{ver}.zip",
                "filesAnalyzed": False,
                "licenseConcluded": lic,
                "licenseDeclared": lic,
                "externalRefs": purl_ref(f"pkg:golang/{mod}@{ver}"),
            }
        )
    return pkgs


# (spdx_suffix, name, version, download_url, spdx_license, purl)
STATIC_DEPS: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "cpp-httplib",
        "cpp-httplib",
        "0.69.0",
        "https://github.com/yhirose/cpp-httplib/releases/tag/v0.69.0",
        "MIT",
        "pkg:github/yhirose/cpp-httplib@v0.69.0",
    ),
    (
        "nlohmann-json",
        "nlohmann/json",
        "3.12.0",
        "https://github.com/nlohmann/json/releases/tag/v3.12.0",
        "MIT",
        "pkg:github/nlohmann/json@v3.12.0",
    ),
    (
        "stb-image",
        "stb_image",
        "2.34",
        "https://github.com/nothings/stb",
        "MIT",
        "pkg:github/nothings/stb@6b5799bae8a1fe3792691ef4b72ae26434c3e799",
    ),
    (
        "stb-vorbis",
        "stb_vorbis",
        "1.25",
        "https://github.com/nothings/stb",
        "MIT",
        "pkg:github/nothings/stb@6b5799bae8a1fe3792691ef4b72ae26434c3e799",
    ),
    (
        "dr-mp3",
        "dr_mp3",
        "0.7.5",
        "https://github.com/mackron/dr_libs",
        "MIT-0",
        "pkg:github/mackron/dr_libs@dfbebc36e7a17a0f9511798c1bd77d96f0e74413",
    ),
    (
        "dr-flac",
        "dr_flac",
        "0.13.5",
        "https://github.com/mackron/dr_libs",
        "MIT-0",
        "pkg:github/mackron/dr_libs@dfbebc36e7a17a0f9511798c1bd77d96f0e74413",
    ),
    (
        "ftxui",
        "FTXUI",
        "7.0.3",
        "https://github.com/ArthurSonzogni/FTXUI",
        "MIT",
        "pkg:github/ArthurSonzogni/FTXUI@f921fad208912747c17d129a8ef75ec7624b6eec",
    ),
    (
        "libopus",
        "libopus",
        "1.6.1",
        "https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz",
        "BSD-3-Clause",
        "pkg:github/xiph/opus@v1.6.1",
    ),
    (
        "ggml-ports",
        "llama.cpp-ggml-ports",
        "b11822",
        "https://github.com/ggml-org/llama.cpp",
        "MIT",
        "pkg:github/ggml-org/llama.cpp@b11822",
    ),
    (
        "openssl",
        "OpenSSL",
        "3.5.10",
        "https://github.com/openssl/openssl/releases/tag/openssl-3.5.10",
        "Apache-2.0",
        "pkg:github/openssl/openssl@openssl-3.5.10",
    ),
    (
        "font-jetbrains-mono",
        "JetBrains Mono",
        "5026800714d07231937d92eb4cceabf06e05d74e",
        "https://github.com/google/fonts",
        "OFL-1.1",
        "pkg:github/google/fonts@5026800714d07231937d92eb4cceabf06e05d74e",
    ),
    (
        "font-ibm-plex-sans",
        "IBM Plex Sans",
        "@ibm/plex-sans@1.3.6",
        "https://github.com/IBM/plex/releases/tag/%40ibm%2Fplex-sans%401.3.6",
        "OFL-1.1",
        "pkg:github/IBM/plex@%40ibm%2Fplex-sans%401.3.6",
    ),
    (
        "cuda-cudart-static",
        "NVIDIA CUDA Runtime (cudart_static)",
        "13.5.37",
        "https://docs.nvidia.com/cuda/eula/index.html",
        "LicenseRef-NVIDIA-CUDA-EULA",
        "pkg:generic/nvidia-cuda-cudart@13.5.37",
    ),
    (
        "llvm-libomp",
        "LLVM OpenMP Runtime (libomp)",
        "therock-10.1",
        "https://github.com/ROCm/llvm-project",
        "Apache-2.0 WITH LLVM-exception",
        "pkg:github/ROCm/llvm-project@d6f6cb691863e9258034ab48c1dfce21689d5606",
    ),
)


def parse_cpp_and_runtime_packages(repo_root: Path) -> list[dict]:
    pkgs: list[dict] = [
        {
            "SPDXID": f"SPDXRef-dep-{suffix}",
            "name": name,
            "versionInfo": ver,
            "downloadLocation": url,
            "filesAnalyzed": False,
            "licenseConcluded": lic,
            "licenseDeclared": lic,
            "externalRefs": purl_ref(purl),
        }
        for suffix, name, ver, url, lic, purl in STATIC_DEPS
    ]
    lock_text = (repo_root / "toolchain/rocm-10.1.lock").read_text(encoding="utf-8")
    for line in lock_text.splitlines():
        m = ROCM_PKG_RE.match(line.strip())
        if not m:
            continue
        pkg, ver = m.group(1), m.group(2)
        pkgs.append(
            {
                "SPDXID": spdx_id("rocm", f"{pkg}-{ver}"),
                "name": pkg,
                "versionInfo": ver,
                "downloadLocation": "https://github.com/ROCm/TheRock/tree/therock-10.1",
                "filesAnalyzed": False,
                "licenseConcluded": NOASSERTION,
                "licenseDeclared": NOASSERTION,
                "externalRefs": purl_ref(f"pkg:pypi/{pkg}@{ver}"),
            }
        )
    transcribe_toml = tomllib.loads((repo_root / "toolchain/transcribe.toml").read_text(encoding="utf-8"))
    tr = transcribe_toml["transcribe"]
    tr_rel = str(tr["release"])
    tr_repo = str(tr["repository"]).rstrip("/")
    pkgs.append(
        {
            "SPDXID": spdx_id("dep", f"transcribe-cpp-{tr_rel}"),
            "name": "transcribe.cpp",
            "versionInfo": tr_rel,
            "downloadLocation": f"{tr_repo}/releases/tag/{tr_rel}",
            "filesAnalyzed": False,
            "licenseConcluded": "MIT",
            "licenseDeclared": "MIT",
            "externalRefs": purl_ref(f"pkg:github/handy-computer/transcribe.cpp@{tr_rel}"),
        }
    )
    return pkgs


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_android_packages(repo_root: Path) -> list[dict]:
    catalog_path = repo_root / "mobile/android/gradle/libs.versions.toml"
    if not catalog_path.is_file():
        return []
    catalog = tomllib.loads(catalog_path.read_text(encoding="utf-8"))
    versions = catalog.get("versions", {})
    compose_bom = str(versions.get("composeBom", ""))
    pkgs: list[dict] = []
    for key, spec in sorted(catalog.get("libraries", {}).items()):
        if key in ANDROID_TEST_LIBS or not isinstance(spec, dict):
            continue
        group = str(spec.get("group", ""))
        name = str(spec.get("name", ""))
        ver_ref = spec.get("version", {}).get("ref") if isinstance(spec.get("version"), dict) else None
        ver = (
            str(versions.get(ver_ref, "")) if ver_ref else (compose_bom if group.startswith("androidx.compose") else "")
        )
        if not group or not name or not ver:
            continue
        coord = f"{group}:{name}"
        pkgs.append(
            {
                "SPDXID": spdx_id("android", f"{group}-{name}-{ver}"),
                "name": coord,
                "versionInfo": ver,
                "downloadLocation": NOASSERTION,
                "filesAnalyzed": False,
                "licenseConcluded": "Apache-2.0",
                "licenseDeclared": "Apache-2.0",
                "externalRefs": purl_ref(f"pkg:maven/{group}/{name}@{ver}"),
            }
        )
    return pkgs


def standalone_asset_packages(
    assets_dir: Path | None, manifest_assets: set[str], version: str, repo: str
) -> list[dict]:
    if assets_dir is None or not assets_dir.is_dir():
        return []
    pkgs: list[dict] = []
    for path in sorted(assets_dir.iterdir()):
        if not path.is_file() or path.is_symlink() or path.suffix != ".apk" or path.name in manifest_assets:
            continue
        pkgs.append(
            {
                "SPDXID": spdx_id("asset", f"android-{path.name}"),
                "name": path.name,
                "versionInfo": version,
                "downloadLocation": f"https://github.com/{repo}/releases/download/v{version}/{path.name}",
                "filesAnalyzed": False,
                "licenseConcluded": "MIT",
                "licenseDeclared": "MIT",
                "checksums": [{"algorithm": "SHA256", "checksumValue": sha256_of(path)}],
                "comment": "platform=android standalone release APK",
            }
        )
    return pkgs


def build_sbom(manifest: dict, repo_root: Path, repo: str = "tobias-nawa/tona", assets_dir: Path | None = None) -> dict:
    version = str(manifest["version"])
    commit = str(manifest["commit"])
    created = str(manifest["released"])
    root_id = "SPDXRef-Tona-Release"

    root_pkg = {
        "SPDXID": root_id,
        "name": "tona",
        "versionInfo": version,
        "downloadLocation": f"https://github.com/{repo}/releases/tag/v{version}",
        "filesAnalyzed": False,
        "licenseConcluded": "MIT",
        "licenseDeclared": "MIT",
        "supplier": "Person: Tobias Nawa",
        "externalRefs": purl_ref(f"pkg:github/{repo}@v{version}"),
        "comment": f"Built from commit {commit}",
    }

    artifacts: list[dict] = []
    relationships: list[dict] = [
        {"spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES", "relatedSpdxElement": root_id}
    ]
    manifest_assets: set[str] = set()
    for entry in sorted(manifest.get("files", []), key=lambda x: (x["platform"], x["asset"])):
        manifest_assets.add(entry["asset"])
        aid = spdx_id("asset", f"{entry['platform']}-{entry['asset']}")
        artifacts.append(
            {
                "SPDXID": aid,
                "name": entry["asset"],
                "versionInfo": version,
                "downloadLocation": f"https://github.com/{repo}/releases/download/v{version}/{entry['asset']}",
                "filesAnalyzed": False,
                "licenseConcluded": NOASSERTION,
                "licenseDeclared": NOASSERTION,
                "checksums": [{"algorithm": "SHA256", "checksumValue": entry["sha256"]}],
                "comment": f"platform={entry['platform']} path={entry['path']}",
            }
        )
        relationships.append({"spdxElementId": root_id, "relationshipType": "CONTAINS", "relatedSpdxElement": aid})

    for extra in standalone_asset_packages(assets_dir, manifest_assets, version, repo):
        artifacts.append(extra)
        relationships.append(
            {"spdxElementId": root_id, "relationshipType": "CONTAINS", "relatedSpdxElement": extra["SPDXID"]}
        )

    deps = parse_cpp_and_runtime_packages(repo_root) + parse_go_packages(repo_root) + parse_android_packages(repo_root)
    for dep in deps:
        relationships.append(
            {"spdxElementId": root_id, "relationshipType": "DEPENDS_ON", "relatedSpdxElement": dep["SPDXID"]}
        )

    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"tona-v{version}",
        "documentNamespace": f"https://github.com/{repo}/releases/tag/v{version}/tona-sbom.spdx.json",
        "creationInfo": {
            "created": created,
            "creators": ["Tool: tona-release-sbom-1.0", "Organization: Tona"],
        },
        "packages": [root_pkg, *artifacts, *deps],
        "relationships": relationships,
    }


def build_mobile_sbom(
    version: str,
    commit: str,
    created: str,
    repo_root: Path,
    repo: str = "tobias-nawa/tona",
    assets_dir: Path | None = None,
) -> dict:
    tag = f"mobile-v{version}"
    root_id = "SPDXRef-Tona-Mobile-Release"
    root_pkg = {
        "SPDXID": root_id,
        "name": "tona-mobile",
        "versionInfo": version,
        "downloadLocation": f"https://github.com/{repo}/releases/tag/{tag}",
        "filesAnalyzed": False,
        "licenseConcluded": "MIT",
        "licenseDeclared": "MIT",
        "supplier": "Person: Tobias Nawa",
        "externalRefs": purl_ref(f"pkg:github/{repo}@{tag}"),
        "comment": f"Built from commit {commit}",
    }

    artifacts: list[dict] = []
    relationships: list[dict] = [
        {"spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES", "relatedSpdxElement": root_id}
    ]
    if assets_dir is not None and assets_dir.is_dir():
        for path in sorted(assets_dir.iterdir()):
            if not path.is_file() or path.is_symlink() or path.suffix not in (".apk", ".aab"):
                continue
            aid = spdx_id("asset", f"mobile-{path.name}")
            artifacts.append(
                {
                    "SPDXID": aid,
                    "name": path.name,
                    "versionInfo": version,
                    "downloadLocation": f"https://github.com/{repo}/releases/download/{tag}/{path.name}",
                    "filesAnalyzed": False,
                    "licenseConcluded": "MIT",
                    "licenseDeclared": "MIT",
                    "checksums": [{"algorithm": "SHA256", "checksumValue": sha256_of(path)}],
                    "comment": f"platform=android mobile release {path.suffix.lstrip('.')}",
                }
            )
            relationships.append({"spdxElementId": root_id, "relationshipType": "CONTAINS", "relatedSpdxElement": aid})

    deps = parse_android_packages(repo_root)
    for dep in deps:
        relationships.append(
            {"spdxElementId": root_id, "relationshipType": "DEPENDS_ON", "relatedSpdxElement": dep["SPDXID"]}
        )

    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"tona-mobile-v{version}",
        "documentNamespace": f"https://github.com/{repo}/releases/tag/{tag}/tona-mobile-v{version}-sbom.spdx.json",
        "creationInfo": {
            "created": created,
            "creators": ["Tool: tona-release-sbom-1.0", "Organization: Tona"],
        },
        "packages": [root_pkg, *artifacts, *deps],
        "relationships": relationships,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=None, type=Path, help="Path to merged manifest.json (desktop release)")
    parser.add_argument("--mobile", action="store_true", help="Generate mobile-vX.Y.Z SPDX 2.3 SBOM")
    parser.add_argument("--version", default="", help="Mobile release version (required with --mobile)")
    parser.add_argument("--commit", default="", help="Git commit SHA (required with --mobile)")
    parser.add_argument("--created", default="", help="ISO-8601 UTC timestamp (required with --mobile)")
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parent.parent, type=Path)
    parser.add_argument("--assets-dir", default=None, type=Path, help="Optional assets dir for mobile APKs/AABs")
    parser.add_argument("--output", required=True, type=Path, help="Output SPDX 2.3 JSON path")
    parser.add_argument("--repo", default="tobias-nawa/tona")
    args = parser.parse_args(argv)
    if args.mobile:
        if not args.version or not args.commit or not args.created:
            parser.error("--mobile requires --version, --commit, and --created")
        sbom = build_mobile_sbom(
            version=args.version,
            commit=args.commit,
            created=args.created,
            repo_root=args.repo_root,
            repo=args.repo,
            assets_dir=args.assets_dir,
        )
    else:
        if args.manifest is None:
            parser.error("--manifest is required unless --mobile is set")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        sbom = build_sbom(manifest, args.repo_root, args.repo, args.assets_dir)
    args.output.write_text(json.dumps(sbom, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"sbom: wrote {len(sbom['packages'])} packages to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
