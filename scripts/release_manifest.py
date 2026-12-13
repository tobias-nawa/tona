#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Create and re-seal the release manifest (schema 1, docs/maintain/release.md).

create   build the unsigned manifest of a freshly built asset directory (scripts/release-build.sh)
reseal   check every file of a downloaded draft against its manifest, then set seq, release time and expiry
         (scripts/release-sign.sh; the result is what gets signed)

The manifest is read by tona with strict validation on known fields, duplicate-key rejection, and bounded forward
compatibility for optional keys and future platform slugs within schema 1. Limits are checked here too, so that a
manifest which the updater would reject is never signed.
"""

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

PRODUCT = "tona"
# One manifest lists the files of every platform; each file names its platform, "any" for the files that are the same
# on all of them (the `tona` script). A client installs the files of its own platform and of "any" and ignores the rest.
PLATFORMS = (
    "linux-x86_64-hip",
    "linux-x86_64-cuda",
    "macos-arm64",
    "windows-x86_64",
    "windows-x86_64-cuda",
    "windows-x86_64-hip",
    "any",
)
# Fields that one release has once: the per-platform builds of one tag must agree on them before they are merged
HEADER_FIELDS = (
    "schema",
    "product",
    "version",
    "seq",
    "released",
    "expires",
    "commit",
    "severity",
    "changelog",
)
MAX_FILES = 1024
MAX_PLATFORM_FILES = 256
MAX_TOTAL = 4 << 30
MAX_MANIFEST = 1 << 20
# kMaxChangelogBytes in engine/update/manifest.cpp
MAX_CHANGELOG = 16384
SEGMENT = re.compile(r"[A-Za-z0-9._+-]+")
PLATFORM_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9_-]{0,46}[a-z0-9])?")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-rc\.[1-9][0-9]*)?")
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class ManifestError(Exception):
    pass


def load_json_no_duplicates(text: str) -> dict:
    def no_dups(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for key, value in pairs:
            if key in out:
                raise ManifestError(f"duplicate key {key!r}")
            out[key] = value
        return out

    data = json.loads(text, object_pairs_hook=no_dups)
    if not isinstance(data, dict):
        raise ManifestError("manifest must be a JSON object")
    return data


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_name(name: str, what: str) -> None:
    if not SEGMENT.fullmatch(name) or name in (".", ".."):
        raise ManifestError(f"{what} {name!r} contains characters outside [A-Za-z0-9._+-]")


def check_platform(platform: str, *, allow_any: bool = True) -> None:
    if not isinstance(platform, str) or not PLATFORM_SLUG.fullmatch(platform):
        raise ManifestError(f"invalid platform slug {platform!r}")
    if not allow_any and platform == "any":
        raise ManifestError("platform 'any' is not allowed here")


def parse_runtime_lock(spec: str) -> tuple[str, str]:
    parts = spec.split("=", 1)
    if len(parts) != 2:
        raise ManifestError(f"--runtime-lock needs PLATFORM=SHA256, got {spec!r}")
    platform, digest = parts
    check_platform(platform, allow_any=False)
    if not SHA256_RE.fullmatch(digest):
        raise ManifestError(f"runtime lock for {platform!r} is not 64 lowercase hex digits")
    return platform, digest


def parse_file_spec(spec: str) -> tuple[str, str, str, str]:
    parts = spec.split(":")
    if len(parts) != 4:
        raise ManifestError(f"--file needs ASSET:PATH:MODE:PLATFORM, got {spec!r}")
    asset, path, mode, platform = parts
    check_platform(platform, allow_any=True)
    check_name(asset, "asset name")
    segments = path.split("/")
    if len(segments) != 2 or segments[0] not in ("bin", "runtime"):
        raise ManifestError(f"path {path!r} must be bin/<name> or runtime/<name>")
    check_name(segments[1], "path segment")
    if mode not in ("0755", "0644"):
        raise ManifestError(f"mode {mode!r} must be 0755 or 0644")
    return asset, path, mode, platform


def file_entry(directory: Path, asset: str, path: str, mode: str, platform: str) -> dict:
    source = directory / asset
    if not source.is_file() or source.is_symlink():
        raise ManifestError(f"asset {asset} is missing or not a regular file")
    return {
        "asset": asset,
        "path": path,
        "platform": platform,
        "size": source.stat().st_size,
        "sha256": sha256_of(source),
        "mode": mode,
    }


def check_paths(files: list[dict]) -> None:
    """A path is unique per platform; a file for "any" takes the path on every platform."""
    for entry in files:
        check_platform(entry["platform"], allow_any=True)
        if not isinstance(entry.get("sha256"), str) or not SHA256_RE.fullmatch(entry["sha256"]):
            raise ManifestError(f"sha256 of {entry.get('asset')!r} is not 64 lowercase hex digits")
    any_paths = [entry["path"] for entry in files if entry["platform"] == "any"]
    if len(set(any_paths)) != len(any_paths):
        raise ManifestError("duplicate path for any")
    platforms = sorted({entry["platform"] for entry in files if entry["platform"] != "any"})
    for platform in platforms:
        paths = [entry["path"] for entry in files if entry["platform"] in (platform, "any")]
        if len(set(paths)) != len(paths):
            raise ManifestError(f"duplicate path for {platform}")
        server = "bin/tona-server.exe" if platform.startswith("windows-") else "bin/tona-server"
        if server not in paths:
            raise ManifestError(f"{platform} has no {server}")


def extract_runtime_locks(manifest: dict) -> dict[str, str]:
    locks: dict[str, str] = {}
    if "runtime_locks" in manifest:
        raw = manifest["runtime_locks"]
        if not isinstance(raw, dict):
            raise ManifestError("runtime_locks must be an object")
        for platform, digest in raw.items():
            check_platform(platform, allow_any=False)
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                raise ManifestError(f"runtime_locks[{platform!r}] is not 64 lowercase hex digits")
            locks[platform] = digest
    if "rocm_lock_sha256" in manifest:
        legacy = manifest["rocm_lock_sha256"]
        if not isinstance(legacy, str) or (legacy and not SHA256_RE.fullmatch(legacy)):
            raise ManifestError("rocm_lock_sha256 is not 64 lowercase hex digits")
        if legacy:
            if "linux-x86_64-hip" in locks and locks["linux-x86_64-hip"] != legacy:
                raise ManifestError("rocm_lock_sha256 conflicts with runtime_locks")
            locks.setdefault("linux-x86_64-hip", legacy)
    return dict(sorted(locks.items()))


def check_platform_limits(files: list[dict]) -> None:
    any_files = [entry for entry in files if entry["platform"] == "any"]
    any_count = len(any_files)
    any_size = sum(entry["size"] for entry in any_files)
    if any_count > MAX_PLATFORM_FILES:
        raise ManifestError(f"{any_count} files for any; allowed are 1..{MAX_PLATFORM_FILES}")
    if any_size > MAX_TOTAL:
        raise ManifestError("total size above 4 GiB for any")
    platforms = sorted({entry["platform"] for entry in files if entry["platform"] != "any"})
    for platform in platforms:
        plat_files = [entry for entry in files if entry["platform"] == platform]
        if len(plat_files) + any_count > MAX_PLATFORM_FILES:
            raise ManifestError(f"{len(plat_files) + any_count} files for {platform}; max {MAX_PLATFORM_FILES}")
        if sum(entry["size"] for entry in plat_files) + any_size > MAX_TOTAL:
            raise ManifestError(f"total size above 4 GiB for {platform}")


def check_changelog(changelog: object) -> None:
    if not isinstance(changelog, str):
        raise ManifestError("changelog must be a string")
    size = len(changelog.encode("utf-8"))
    if size > MAX_CHANGELOG:
        raise ManifestError(f"changelog is {size} bytes; max {MAX_CHANGELOG}")
    for char in changelog:
        if (ord(char) < 0x20 and char != "\n") or ord(char) == 0x7F:
            raise ManifestError(f"changelog contains control character {char!r}")


def validate(manifest: dict) -> None:
    files = manifest["files"]
    if not 0 < len(files) <= MAX_FILES:
        raise ManifestError(f"{len(files)} files; allowed are 1..{MAX_FILES}")
    check_platform_limits(files)
    assets = [entry["asset"] for entry in files]
    if len(set(assets)) != len(assets):
        raise ManifestError("duplicate asset")
    check_paths(files)
    locks = extract_runtime_locks(manifest)
    for platform in sorted({entry["platform"] for entry in files if entry["path"].startswith("runtime/")}):
        if platform not in locks:
            raise ManifestError(f"runtime_locks[{platform!r}] is required when runtime files are present")
    if not VERSION.fullmatch(manifest["version"]):
        raise ManifestError(f"version {manifest['version']!r} is not X.Y.Z")
    if manifest["seq"] < 1:
        raise ManifestError("seq must be a positive integer")
    if manifest["severity"] not in ("normal", "security"):
        raise ManifestError("severity must be normal or security")
    check_changelog(manifest["changelog"])
    if len(json.dumps(manifest).encode()) > MAX_MANIFEST:
        raise ManifestError("manifest above 1 MiB")


def write(manifest: dict, output: Path) -> None:
    validate(manifest)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def stamp(moment: dt.datetime) -> str:
    return moment.strftime(TIME_FORMAT)


def create(args: argparse.Namespace) -> None:
    directory = Path(args.dir)
    released = dt.datetime.fromtimestamp(int(args.source_date_epoch), dt.UTC)
    entries = [file_entry(directory, *parse_file_spec(spec)) for spec in args.file]
    runtime_locks: dict[str, str] = {}
    for spec in args.runtime_lock:
        platform, digest = parse_runtime_lock(spec)
        if platform in runtime_locks and runtime_locks[platform] != digest:
            raise ManifestError(f"conflicting --runtime-lock for {platform!r}")
        runtime_locks[platform] = digest
    if args.lock_sha256:
        if not SHA256_RE.fullmatch(args.lock_sha256):
            raise ManifestError("--lock-sha256 is not 64 lowercase hex digits")
        if "linux-x86_64-hip" in runtime_locks and runtime_locks["linux-x86_64-hip"] != args.lock_sha256:
            raise ManifestError("--lock-sha256 conflicts with --runtime-lock for linux-x86_64-hip")
        runtime_locks.setdefault("linux-x86_64-hip", args.lock_sha256)
    manifest = {
        "schema": 1,
        "product": PRODUCT,
        "version": args.version,
        "seq": args.seq,
        "released": stamp(released),
        "expires": stamp(released + dt.timedelta(days=args.expires_days)),
        "commit": args.commit,
        "runtime_locks": dict(sorted(runtime_locks.items())),
        "severity": args.severity,
        "changelog": args.changelog,
        "files": sorted(entries, key=lambda entry: (entry["platform"], entry["path"])),
    }
    write(manifest, Path(args.output))


def reseal(args: argparse.Namespace) -> None:
    directory = Path(args.dir)
    manifest = load_json_no_duplicates(Path(args.manifest).read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        current = file_entry(directory, entry["asset"], entry["path"], entry["mode"], entry["platform"])
        if current != entry:
            raise ManifestError(f"{entry['asset']} differs from the draft manifest (size or sha256)")
    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    manifest["seq"] = args.seq
    manifest["released"] = stamp(now)
    manifest["expires"] = stamp(now + dt.timedelta(days=args.expires_days))
    if args.severity:
        manifest["severity"] = args.severity
    write(manifest, Path(args.output))


def refresh(args: argparse.Namespace) -> None:
    """Recompute size and sha256 of existing manifest entries after in-place code signing."""
    directory = Path(args.dir)
    manifest = load_json_no_duplicates(Path(args.manifest).read_text(encoding="utf-8"))
    manifest["files"] = [
        file_entry(directory, entry["asset"], entry["path"], entry["mode"], entry["platform"])
        for entry in manifest["files"]
    ]
    write(manifest, Path(args.output))


def merge_runtime_locks(parts: list[dict]) -> dict[str, str]:
    merged_locks: dict[str, str] = {}
    for part in parts:
        for platform, digest in extract_runtime_locks(part).items():
            if platform in merged_locks and merged_locks[platform] != digest:
                raise ManifestError(
                    f"the builds disagree on runtime_locks[{platform!r}]: {merged_locks[platform]!r} and {digest!r}"
                )
            merged_locks[platform] = digest
    return dict(sorted(merged_locks.items()))


def merge(args: argparse.Namespace) -> None:
    """One manifest from the manifests of the per-platform builds of the same tag (the release workflow)."""
    parts = [load_json_no_duplicates(Path(name).read_text(encoding="utf-8")) for name in args.manifest]
    merged = {key: parts[0][key] for key in parts[0] if key not in ("files", "runtime_locks", "rocm_lock_sha256")}
    for part in parts[1:]:
        for key in HEADER_FIELDS:
            if part[key] != merged[key]:
                raise ManifestError(f"the builds disagree on {key!r}: {merged[key]!r} and {part[key]!r}")
    ordered: dict = {}
    for key in HEADER_FIELDS:
        ordered[key] = merged[key]
        if key == "commit":
            ordered["runtime_locks"] = merge_runtime_locks(parts)
    for key, value in merged.items():
        ordered.setdefault(key, value)
    files = [entry for part in parts for entry in part["files"]]
    ordered["files"] = sorted(files, key=lambda entry: (entry["platform"], entry["path"]))
    write(ordered, Path(args.output))


def field(manifest_path: str, name: str) -> None:
    value = load_json_no_duplicates(Path(manifest_path).read_text(encoding="utf-8"))[name]
    sys.stdout.buffer.write(f"{value}\n".encode())
    sys.stdout.buffer.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("create", help="unsigned manifest of an asset directory")
    make.add_argument("--dir", required=True)
    make.add_argument("--output", required=True)
    make.add_argument("--version", required=True)
    make.add_argument("--seq", type=int, required=True)
    make.add_argument("--expires-days", type=int, required=True)
    make.add_argument("--source-date-epoch", required=True)
    make.add_argument("--commit", required=True)
    make.add_argument("--runtime-lock", action="append", default=[], help="PLATFORM=SHA256, repeatable")
    make.add_argument("--lock-sha256", default="", help="deprecated alias for --runtime-lock linux-x86_64-hip=SHA256")
    make.add_argument("--severity", default="normal")
    make.add_argument("--changelog", default="")
    make.add_argument("--file", action="append", default=[], help="ASSET:PATH:MODE:PLATFORM, repeatable")
    make.set_defaults(run=create)

    join = sub.add_parser("merge", help="one manifest from the manifests of several platform builds of one tag")
    join.add_argument("--output", required=True)
    join.add_argument("--manifest", action="append", required=True, help="repeatable, at least two")
    join.set_defaults(run=merge)

    seal = sub.add_parser("reseal", help="verify a downloaded draft and set seq and expiry")
    seal.add_argument("--dir", required=True)
    seal.add_argument("--manifest", required=True)
    seal.add_argument("--output", required=True)
    seal.add_argument("--seq", type=int, required=True)
    seal.add_argument("--expires-days", type=int, required=True)
    seal.add_argument("--severity", choices=["normal", "security"])
    seal.set_defaults(run=reseal)

    rehash = sub.add_parser("refresh", help="recompute size and sha256 of existing entries after code signing")
    rehash.add_argument("--dir", required=True)
    rehash.add_argument("--manifest", required=True)
    rehash.add_argument("--output", required=True)
    rehash.set_defaults(run=refresh)

    get = sub.add_parser("get", help="print one top-level field of a manifest")
    get.add_argument("--manifest", required=True)
    get.add_argument("name")
    get.set_defaults(run=lambda a: field(a.manifest, a.name))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        args.run(args)
    except (ManifestError, OSError, KeyError, ValueError) as error:
        print(f"release_manifest: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
