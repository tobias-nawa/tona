# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Minisign key and signature in pure Python (standard library only), for the throw-away key of the end-to-end test
(tools/e2e_cpu.py). Ed25519 follows RFC 8032 section 6 (the reference code, not constant time: the key lives for one
test run and never leaves the machine). The signature file format is that of engine/update/minisig.h: the BLAKE2b-512
hash of the file is signed ("ED"), then the trusted comment with the signature.
"""

import base64
import hashlib
import os

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
I = pow(2, (P - 1) // 4, P)  # noqa: E741
BASE_Y = 4 * pow(5, P - 2, P) % P


def _inv(x: int) -> int:
    return pow(x, P - 2, P)


def _x_of(y: int, sign: int) -> int:
    xx = (y * y - 1) * _inv(D * y * y + 1) % P
    x = pow(xx, (P + 3) // 8, P)
    if (x * x - xx) % P:
        x = x * I % P
    return P - x if x & 1 != sign else x


BASE = (_x_of(BASE_Y, 0), BASE_Y)


def _add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    (x1, y1), (x2, y2) = a, b
    t = D * x1 * x2 * y1 * y2 % P
    return (x1 * y2 + x2 * y1) * _inv(1 + t) % P, (y1 * y2 + x1 * x2) * _inv(1 - t) % P


def _mul(point: tuple[int, int], n: int) -> tuple[int, int]:
    result = (0, 1)
    while n:
        if n & 1:
            result = _add(result, point)
        point = _add(point, point)
        n >>= 1
    return result


def _encode(point: tuple[int, int]) -> bytes:
    x, y = point
    return (y | (x & 1) << 255).to_bytes(32, "little")


def _expand(seed: bytes) -> tuple[int, bytes]:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def public_key(seed: bytes) -> bytes:
    return _encode(_mul(BASE, _expand(seed)[0]))


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    a, prefix = _expand(seed)
    pub = _encode(_mul(BASE, a))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % L
    r_enc = _encode(_mul(BASE, r))
    k = int.from_bytes(hashlib.sha512(r_enc + pub + message).digest(), "little") % L
    return r_enc + ((r + k * a) % L).to_bytes(32, "little")


class Key:
    """A minisign key pair: 32-byte seed and 8-byte key id."""

    def __init__(self, seed: bytes | None = None, key_id: bytes | None = None) -> None:
        self.seed = seed or os.urandom(32)
        self.key_id = key_id or os.urandom(8)

    @property
    def public_line(self) -> str:
        """The base64 line of minisign.pub (what -DTONA_E2E_PUBLIC_KEY takes)."""
        return base64.b64encode(b"Ed" + self.key_id + public_key(self.seed)).decode()

    def sign(self, data: bytes, comment: str) -> str:
        """The text of a .minisig file for `data` with the trusted comment."""
        sig = ed25519_sign(self.seed, hashlib.blake2b(data, digest_size=64).digest())
        head = base64.b64encode(b"ED" + self.key_id + sig).decode()
        global_sig = base64.b64encode(ed25519_sign(self.seed, sig + comment.encode())).decode()
        lines = [
            "untrusted comment: signature from minisign secret key",
            head,
            f"trusted comment: {comment}",
            global_sig,
        ]
        return "\n".join(lines) + "\n"
