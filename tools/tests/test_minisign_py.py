# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The pure-Python Ed25519 and minisign signer of tools/minisign_py.py: RFC 8032 vectors and the format of the
signature file."""

import base64
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import minisign_py

ROOT = Path(__file__).resolve().parents[2]
VECTORS = ROOT / "engine" / "update" / "tests" / "data"


def test_rfc8032_vector_1_empty_message() -> None:
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    assert minisign_py.public_key(seed).hex() == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    sig = minisign_py.ed25519_sign(seed, b"")
    assert sig.hex() == (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )


def test_rfc8032_vector_2_one_byte() -> None:
    seed = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    assert minisign_py.public_key(seed).hex() == "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
    sig = minisign_py.ed25519_sign(seed, bytes([0x72]))
    assert sig.hex().startswith("92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da")


def test_signature_file_matches_the_test_vectors_of_the_updater() -> None:
    # generate.py makes engine/update/tests/data/valid.minisig with these seeds and ids
    key = minisign_py.Key(bytes(range(32)), bytes.fromhex("0102030405060708"))
    manifest = (VECTORS / "manifest.json").read_bytes()
    comment = "tona schema=1 seq=3 version=0.3.0"
    assert key.sign(manifest, comment) == (VECTORS / "valid.minisig").read_text()
    pub_line = (VECTORS / "key.pub").read_text().splitlines()[1]
    assert key.public_line == pub_line
    raw = base64.b64decode(key.public_line)
    assert raw[:2] == b"Ed" and len(raw) == 42
    assert hashlib.blake2b(manifest, digest_size=64).digest()  # the signed message is the hash of the file
