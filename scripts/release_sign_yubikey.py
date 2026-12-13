#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Sign a release manifest in standard minisign (prehashed ED) format using a YubiKey 5 PIV Ed25519 key.

Subcommands:
  pubkey  Convert a PEM Ed25519 public key (or the plugged-in YubiKey slot 9c key) to a minisign .pub file.
  sign    Sign a file on the plugged-in YubiKey (PIV slot 9c, Ed25519) and write a standard .minisig file.

Both `minisign -V -H` and Tona's built-in updater (`engine/update/minisig.cpp`) verify the output without changes.
Requires system `yubikey-manager` (`ykman` / `yubikit`) and `pcscd` on the maintainer's machine only.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import sys
from collections.abc import Callable
from pathlib import Path

PUBLIC_ID_DOMAIN = b"tona-yubikey-piv-ed25519-v1:"
PUB_PREFIX = b"Ed"
SIG_PREFIX = b"ED"
PUB_RAW_LEN = 42
PUBLIC_KEY_LEN = 32
PUBLIC_ID_LEN = 8
SIG_LEN = 64
UNTRUSTED_COMMENT = "signature from tona yubikey piv"


class YubiSignError(Exception):
    pass


def derive_public_id(raw_public: bytes) -> bytes:
    """Deterministic 8-byte minisign public id derived from the 32-byte Ed25519 public key."""
    if len(raw_public) != PUBLIC_KEY_LEN:
        raise YubiSignError(f"expected {PUBLIC_KEY_LEN}-byte Ed25519 public key, got {len(raw_public)}")
    return hashlib.sha256(PUBLIC_ID_DOMAIN + raw_public).digest()[:PUBLIC_ID_LEN]


def format_public_key(raw_public: bytes, public_id: bytes | None = None) -> str:
    """Format a 32-byte Ed25519 public key as a standard two-line minisign .pub file."""
    pid = derive_public_id(raw_public) if public_id is None else public_id
    if len(pid) != PUBLIC_ID_LEN:
        raise YubiSignError(f"expected {PUBLIC_ID_LEN}-byte public id, got {len(pid)}")
    # minisign displays the 8-byte public id in little-endian uppercase hex in the untrusted comment
    pid_hex = pid[::-1].hex().upper()
    b64 = base64.b64encode(PUB_PREFIX + pid + raw_public).decode("ascii")
    return f"untrusted comment: minisign public key {pid_hex}\n{b64}\n"


def parse_public_key(text: str) -> tuple[bytes, bytes]:
    """Parse a standard two-line minisign .pub file into (public_id, raw_public)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 2 or not lines[0].startswith("untrusted comment:"):
        raise YubiSignError("malformed minisign public key file (expected 2 lines)")
    raw = base64.b64decode(lines[1], validate=True)
    if len(raw) != PUB_RAW_LEN or raw[:2] != PUB_PREFIX:
        raise YubiSignError("malformed minisign public key payload")
    return raw[2 : 2 + PUBLIC_ID_LEN], raw[2 + PUBLIC_ID_LEN :]


def format_minisig(pub_id: bytes, file_sig: bytes, comment: str, global_sig: bytes) -> str:
    """Assemble a strict four-line prehashed (ED) minisign signature."""
    if len(pub_id) != PUBLIC_ID_LEN or len(file_sig) != SIG_LEN or len(global_sig) != SIG_LEN:
        raise YubiSignError("invalid signature or public id length")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in comment):
        raise YubiSignError("signed comment contains non-printable characters")
    sig_line = base64.b64encode(SIG_PREFIX + pub_id + file_sig).decode("ascii")
    global_line = base64.b64encode(global_sig).decode("ascii")
    return f"untrusted comment: {UNTRUSTED_COMMENT}\n{sig_line}\ntrusted comment: {comment}\n{global_line}\n"


def sign_minisig_bytes(
    data: bytes,
    pub_id: bytes,
    comment: str,
    ed25519_sign: Callable[[bytes, str], bytes],
) -> str:
    """Compute prehashed minisign signature via an Ed25519 signing callback."""
    digest = hashlib.blake2b(data, digest_size=64).digest()
    file_sig = ed25519_sign(digest, "1/2: manifest digest")
    global_msg = file_sig + comment.encode("utf-8")
    global_sig = ed25519_sign(global_msg, "2/2: signed comment")
    return format_minisig(pub_id, file_sig, comment, global_sig)


ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


def load_pem_ed25519(path: Path) -> bytes:
    """Extract the raw 32-byte Ed25519 public key from a standard SubjectPublicKeyInfo PEM file."""
    body = "".join(
        line.strip() for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("-----")
    )
    der = base64.b64decode(body, validate=True)
    if len(der) != len(ED25519_SPKI_PREFIX) + PUBLIC_KEY_LEN or not der.startswith(ED25519_SPKI_PREFIX):
        raise YubiSignError(f"{path} does not contain a standard Ed25519 SPKI public key")
    return der[len(ED25519_SPKI_PREFIX) :]


def _open_piv_device():
    from ykman.device import list_all_devices

    devices = list_all_devices()
    if not devices:
        raise YubiSignError("no YubiKey found (insert your YubiKey and ensure pcscd is running)")
    if len(devices) > 1:
        raise YubiSignError("multiple YubiKeys connected; insert only the signing YubiKey")
    return devices[0][0]


def read_card_public_key() -> bytes:
    """Read the raw 32-byte Ed25519 public key from PIV slot 9c of the plugged-in YubiKey."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from yubikit.core.smartcard import SmartCardConnection
    from yubikit.piv import KEY_TYPE as PIV_ALG
    from yubikit.piv import SLOT, PivSession

    dev = _open_piv_device()
    with dev.open_connection(SmartCardConnection) as conn:
        meta = PivSession(conn).get_slot_metadata(SLOT.SIGNATURE)
        if meta.key_type != PIV_ALG.ED25519 or not isinstance(meta.public_key, Ed25519PublicKey):
            raise YubiSignError("PIV slot 9c does not hold an Ed25519 key")
        return meta.public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def cmd_pubkey(args: argparse.Namespace) -> None:
    raw = read_card_public_key() if args.from_card else load_pem_ed25519(Path(args.pem))
    text = format_public_key(raw)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.flush()


def _verify_piv_pin(piv: object) -> None:
    piv.verify_pin(getpass.getpass("YubiKey PIV PIN: "))  # type: ignore[attr-defined]


def _sign_with_piv(data: bytes, pub_id: bytes, expected_public: bytes, comment: str) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from yubikit.core.smartcard import SmartCardConnection
    from yubikit.piv import KEY_TYPE as PIV_ALG
    from yubikit.piv import SLOT, PivSession

    dev = _open_piv_device()
    with dev.open_connection(SmartCardConnection) as conn:
        piv = PivSession(conn)
        meta = piv.get_slot_metadata(SLOT.SIGNATURE)
        if meta.key_type != PIV_ALG.ED25519 or not isinstance(meta.public_key, Ed25519PublicKey):
            raise YubiSignError("PIV slot 9c does not hold an Ed25519 key")
        card_public = meta.public_key.public_bytes(Encoding.Raw, PublicFormat.Raw)
        if card_public != expected_public:
            raise YubiSignError("plugged-in YubiKey slot 9c public key does not match --pubkey")
        _verify_piv_pin(piv)

        def hw_sign(payload: bytes, label: str) -> bytes:
            print(f"Touch your YubiKey ({label})...", file=sys.stderr, flush=True)
            return piv.sign(SLOT.SIGNATURE, PIV_ALG.ED25519, payload, None)

        return sign_minisig_bytes(data, pub_id, comment, hw_sign)


def cmd_sign(args: argparse.Namespace) -> None:
    pub_id, expected_public = parse_public_key(Path(args.public_key_file).read_text(encoding="utf-8"))
    data = Path(args.message).read_bytes()
    signature_doc = _sign_with_piv(data, pub_id, expected_public, args.comment)
    out = Path(args.output) if args.output else Path(f"{args.message}.minisig")
    out.write_text(signature_doc, encoding="utf-8", newline="\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    pub = sub.add_parser("pubkey", help="convert PEM or YubiKey slot 9c Ed25519 key to minisign .pub")
    src = pub.add_mutually_exclusive_group(required=True)
    src.add_argument("--pem", help="Ed25519 public key PEM file from ykman piv keys generate")
    src.add_argument("--from-card", action="store_true", help="read public key directly from YubiKey slot 9c")
    pub.add_argument("--output", help="write .pub file to path (default: stdout)")
    pub.set_defaults(run=cmd_pubkey)

    sgn = sub.add_parser("sign", help="sign a file using YubiKey PIV slot 9c and write .minisig")
    sgn.add_argument(
        "--pubkey",
        dest="public_key_file",
        required=True,
        help="expected minisign .pub file (e.g. release/main.pub)",
    )
    sgn.add_argument("--message", "-m", required=True, help="file to sign (e.g. manifest.json)")
    sgn.add_argument("--trusted-comment", "-t", dest="comment", required=True, help="signed minisign comment text")
    sgn.add_argument("--output", "-x", help="output .minisig path (default: <message>.minisig)")
    sgn.set_defaults(run=cmd_sign)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        args.run(args)
    except (YubiSignError, OSError, ValueError) as error:
        print(f"release_sign_yubikey: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
