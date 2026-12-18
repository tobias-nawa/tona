#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Fetches manifest.json and manifest.json.minisig of a published release from the address `tona setup` uses and
verifies the signature with the release keys (release/*.pub). Standard library only.

    python3 -I tools/check_release_url.py 1.0.0-rc.3
    python3 -I tools/check_release_url.py --base http://127.0.0.1:8000 1.0.0

The address is <base>/download/v<version>/manifest.json[.minisig], as in engine/update/config.h. Exit status 0 when
both files were fetched, the signature matches a release key, and the manifest names the same version; 1 otherwise.
"""

import argparse
import base64
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import minisign_py as ms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "https://github.com/tobias-nawa/tona/releases"
MAX_BYTES = 1 << 20  # as kMaxManifestBytes in the updater


class CheckError(Exception):
    pass


def fetch(url: str) -> bytes:
    if not (url.startswith("https://") or url.startswith("http://127.0.0.1:")):
        raise CheckError(f"refusing a non-https address: {url}")
    try:
        with urllib.request.urlopen(url, timeout=30) as res:
            data = res.read(MAX_BYTES + 1)
    except OSError as e:
        raise CheckError(f"download failed ({url}): {e}") from e
    if len(data) > MAX_BYTES:
        raise CheckError(f"{url} is larger than 1 MiB")
    return data


def load_keys(directory: Path) -> dict[bytes, bytes]:
    """Key id -> 32-byte public key, from every release/*.pub."""
    keys: dict[bytes, bytes] = {}
    for path in sorted(directory.glob("*.pub")):
        raw = base64.b64decode(path.read_text(encoding="utf-8").splitlines()[1])
        if len(raw) != 42 or raw[:2] != b"Ed":
            raise CheckError(f"{path} is not a minisign public key")
        keys[raw[2:10]] = raw[10:]
    if not keys:
        raise CheckError(f"no release keys in {directory}")
    return keys


def _decode_point(enc: bytes) -> tuple[int, int]:
    n = int.from_bytes(enc, "little")
    y, sign = n & ((1 << 255) - 1), n >> 255
    if y >= ms.P:
        raise CheckError("invalid curve point")
    x = ms._x_of(y, sign)
    if (-x * x + y * y - 1 - ms.D * x * x * y * y) % ms.P:
        raise CheckError("invalid curve point")
    return x, y


def ed25519_verify(pub: bytes, message: bytes, sig: bytes) -> bool:
    if len(sig) != 64 or int.from_bytes(sig[32:], "little") >= ms.L:
        return False
    try:
        r_point, a_point = _decode_point(sig[:32]), _decode_point(pub)
    except CheckError:
        return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + pub + message).digest(), "little") % ms.L
    left = ms._mul(ms.BASE, int.from_bytes(sig[32:], "little"))
    return ms._encode(left) == ms._encode(ms._add(r_point, ms._mul(a_point, k)))


def verify(manifest: bytes, signature: str, keys: dict[bytes, bytes]) -> str:
    """Returns the trusted comment; raises CheckError unless both signatures match a key in `keys`."""
    lines = signature.rstrip("\n").split("\n")
    if len(lines) != 4 or not lines[2].startswith("trusted comment: "):
        raise CheckError("the signature file is not a minisign file with a trusted comment")
    raw, global_sig = base64.b64decode(lines[1]), base64.b64decode(lines[3])
    if len(raw) != 74 or raw[:2] != b"ED":
        raise CheckError("the signature is not a prehashed minisign signature")
    key_id, sig = raw[2:10], raw[10:]
    if key_id not in keys:
        raise CheckError(f"signed with key {key_id[::-1].hex().upper()}, which is not a release key")
    comment = lines[2][len("trusted comment: ") :]
    if not ed25519_verify(keys[key_id], hashlib.blake2b(manifest, digest_size=64).digest(), sig):
        raise CheckError("the signature does not match manifest.json")
    if not ed25519_verify(keys[key_id], sig + comment.encode(), global_sig):
        raise CheckError("the trusted comment is not signed by the release key")
    return comment


def check(base: str, version: str, keys_dir: Path) -> str:
    prefix = f"{base}/download/v{version}"
    signature = fetch(prefix + "/manifest.json.minisig").decode("utf-8", "strict")
    manifest = fetch(prefix + "/manifest.json")
    comment = verify(manifest, signature, load_keys(keys_dir))
    try:
        named = json.loads(manifest)["version"]
    except (ValueError, KeyError, TypeError) as e:
        raise CheckError("manifest.json has no version") from e
    if named != version or f"version={version}" not in comment.split():
        raise CheckError(f"the release at {prefix} is version {named}, not {version}")
    return comment


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version", help="release version without the leading v, for example 1.0.0-rc.3")
    ap.add_argument("--base", default=DEFAULT_BASE, help="release address (default: the GitHub releases of Tona)")
    ap.add_argument("--keys", type=Path, default=ROOT / "release", help="folder with the *.pub release keys")
    args = ap.parse_args()
    try:
        comment = check(args.base.rstrip("/"), args.version.removeprefix("v"), args.keys)
    except (CheckError, UnicodeDecodeError, ValueError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"ok: {comment}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
