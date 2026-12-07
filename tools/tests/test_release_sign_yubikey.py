# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/release_sign_yubikey.py: YubiKey PIV Ed25519 output matches standard prehashed minisign format."""

import base64
import hashlib
import shutil
import subprocess

import pytest
from conftest import load_script

yk = load_script("scripts/release_sign_yubikey.py")


def test_pubkey_roundtrip_and_deterministic_id() -> None:
    raw = bytes(range(32))
    text = yk.format_public_key(raw)
    pid, parsed = yk.parse_public_key(text)
    assert parsed == raw
    assert pid == yk.derive_public_id(raw)
    assert text.splitlines()[1].startswith("RW")


def test_pem_loader_roundtrip(tmp_path) -> None:
    raw = bytes(range(10, 42))
    pem_b64 = base64.b64encode(yk.ED25519_SPKI_PREFIX + raw).decode("ascii")
    pem = tmp_path / "key.pem"
    pem.write_text(f"-----BEGIN PUBLIC KEY-----\n{pem_b64}\n-----END PUBLIC KEY-----\n", encoding="utf-8")
    assert yk.load_pem_ed25519(pem) == raw


def test_sign_minisig_structure_and_digest_inputs() -> None:
    raw_public = bytes(range(32))
    pid = yk.derive_public_id(raw_public)
    payload = b'{"schema":1,"version":"1.0.0"}\n'
    trusted = "tona schema=1 seq=1 version=1.0.0"
    calls: list[tuple[bytes, str]] = []

    def fake_hw_sign(msg: bytes, label: str) -> bytes:
        calls.append((msg, label))
        return hashlib.sha512(msg).digest()

    sig_text = yk.sign_minisig_bytes(payload, pid, trusted, fake_hw_sign)
    lines = sig_text.splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("untrusted comment: ")
    assert lines[2] == f"trusted comment: {trusted}"
    assert len(calls) == 2
    assert calls[0][0] == hashlib.blake2b(payload, digest_size=64).digest()
    head = base64.b64decode(lines[1])
    assert head[:2] == b"ED" and head[2:10] == pid and len(head) == 74
    assert calls[1][0] == head[10:] + trusted.encode("utf-8")
    assert len(base64.b64decode(lines[3])) == 64


def test_sign_minisig_verifies_with_minisign_cli(tmp_path) -> None:
    ed = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    if not shutil.which("minisign"):
        pytest.skip("minisign not installed")

    signer = ed.Ed25519PrivateKey.generate()
    raw_public = signer.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)
    pub_text = yk.format_public_key(raw_public)
    pid, _ = yk.parse_public_key(pub_text)
    payload = b'{"schema":1,"version":"1.0.0"}\n'
    trusted = "tona schema=1 seq=1 version=1.0.0"

    sig_text = yk.sign_minisig_bytes(payload, pid, trusted, lambda msg, _: signer.sign(msg))
    pub_file, msg_file, sig_file = tmp_path / "test.pub", tmp_path / "manifest.json", tmp_path / "manifest.json.minisig"
    pub_file.write_text(pub_text, encoding="utf-8")
    msg_file.write_bytes(payload)
    sig_file.write_text(sig_text, encoding="utf-8")

    res = subprocess.run(
        ["minisign", "-V", "-H", "-p", str(pub_file), "-m", str(msg_file)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert trusted in res.stdout


def test_rejects_non_printable_trusted_comment() -> None:
    with pytest.raises(yk.YubiSignError):
        yk.format_minisig(b"12345678", b"a" * 64, "bad\nline", b"b" * 64)


def test_validation_errors(tmp_path) -> None:
    with pytest.raises(yk.YubiSignError):
        yk.derive_public_id(b"short")
    with pytest.raises(yk.YubiSignError):
        yk.format_public_key(bytes(32), public_id=b"bad")
    with pytest.raises(yk.YubiSignError):
        yk.parse_public_key("only one line\n")
    with pytest.raises(yk.YubiSignError):
        yk.parse_public_key("untrusted comment: x\n" + base64.b64encode(b"XX" + bytes(40)).decode("ascii") + "\n")
    with pytest.raises(yk.YubiSignError):
        yk.format_minisig(b"short", b"a" * 64, "ok", b"b" * 64)
    bad_pem = tmp_path / "bad.pem"
    bad_pem.write_text("-----BEGIN PUBLIC KEY-----\nAAAA\n-----END PUBLIC KEY-----\n", encoding="utf-8")
    with pytest.raises(yk.YubiSignError):
        yk.load_pem_ed25519(bad_pem)


def test_cli_pubkey_and_sign_and_errors(tmp_path, monkeypatch, capsys) -> None:
    raw = bytes(range(32))
    pem_b64 = base64.b64encode(yk.ED25519_SPKI_PREFIX + raw).decode("ascii")
    pem = tmp_path / "k.pem"
    pem.write_text(f"-----BEGIN PUBLIC KEY-----\n{pem_b64}\n-----END PUBLIC KEY-----\n", encoding="utf-8")
    pub_out = tmp_path / "out.pub"

    monkeypatch.setattr("sys.argv", ["release_sign_yubikey.py", "pubkey", "--pem", str(pem), "--output", str(pub_out)])
    assert yk.main() == 0
    assert pub_out.read_text(encoding="utf-8") == yk.format_public_key(raw)

    monkeypatch.setattr("sys.argv", ["release_sign_yubikey.py", "pubkey", "--pem", str(pem)])
    assert yk.main() == 0
    assert capsys.readouterr().out == yk.format_public_key(raw)

    msg = tmp_path / "manifest.json"
    msg.write_bytes(b'{"v":1}\n')
    sig_out = tmp_path / "custom.minisig"
    monkeypatch.setattr(
        yk,
        "_sign_with_piv",
        lambda data, pub_id, _exp, tc: yk.sign_minisig_bytes(data, pub_id, tc, lambda m, _: hashlib.sha512(m).digest()),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "release_sign_yubikey.py",
            "sign",
            "--pubkey",
            str(pub_out),
            "-m",
            str(msg),
            "-t",
            "tona schema=1 seq=1 version=1.0.0",
            "-x",
            str(sig_out),
        ],
    )
    assert yk.main() == 0
    assert len(sig_out.read_text(encoding="utf-8").splitlines()) == 4

    monkeypatch.setattr("sys.argv", ["release_sign_yubikey.py", "pubkey", "--pem", str(tmp_path / "missing.pem")])
    assert yk.main() == 1
    assert "release_sign_yubikey:" in capsys.readouterr().err


def _install_fake_piv_modules(monkeypatch, devices: list, card_raw: bytes, key_type: str = "ED25519") -> None:
    import sys
    import types

    class FakePubKey:
        def public_bytes(self, _enc, _fmt) -> bytes:
            return card_raw

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class FakeDev:
        def open_connection(self, _cls):
            return FakeConn()

    class FakePivSession:
        def __init__(self, _conn):
            self.pin_ok = False

        def get_slot_metadata(self, _slot):
            return types.SimpleNamespace(key_type=key_type, public_key=FakePubKey())

        def verify_pin(self, pin: str) -> None:
            assert pin == "123456"
            self.pin_ok = True

        def sign(self, _slot, _alg, payload: bytes, _hash_alg) -> bytes:
            assert self.pin_ok
            return hashlib.sha512(payload).digest()

    mod_map = {
        "cryptography": types.ModuleType("cryptography"),
        "cryptography.hazmat": types.ModuleType("cryptography.hazmat"),
        "cryptography.hazmat.primitives": types.ModuleType("cryptography.hazmat.primitives"),
        "cryptography.hazmat.primitives.asymmetric": types.ModuleType("cryptography.hazmat.primitives.asymmetric"),
        "cryptography.hazmat.primitives.asymmetric.ed25519": types.SimpleNamespace(Ed25519PublicKey=FakePubKey),
        "cryptography.hazmat.primitives.serialization": types.SimpleNamespace(
            Encoding=types.SimpleNamespace(Raw="raw"),
            PublicFormat=types.SimpleNamespace(Raw="raw"),
        ),
        "ykman": types.ModuleType("ykman"),
        "ykman.device": types.SimpleNamespace(list_all_devices=lambda: [(FakeDev(), None) for _ in devices]),
        "yubikit": types.ModuleType("yubikit"),
        "yubikit.core": types.ModuleType("yubikit.core"),
        "yubikit.core.smartcard": types.SimpleNamespace(SmartCardConnection=object),
        "yubikit.piv": types.SimpleNamespace(
            KEY_TYPE=types.SimpleNamespace(ED25519="ED25519"),
            SLOT=types.SimpleNamespace(SIGNATURE=0x9C),
            PivSession=FakePivSession,
        ),
    }
    for name, mod in mod_map.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_piv_device_and_signing_paths(monkeypatch) -> None:
    raw = bytes(range(32))
    pid = yk.derive_public_id(raw)

    _install_fake_piv_modules(monkeypatch, [], raw)
    with pytest.raises(yk.YubiSignError, match="no YubiKey"):
        yk.read_card_public_key()

    _install_fake_piv_modules(monkeypatch, [1, 2], raw)
    with pytest.raises(yk.YubiSignError, match="multiple YubiKeys"):
        yk.read_card_public_key()

    _install_fake_piv_modules(monkeypatch, [1], raw, key_type="RSA2048")
    with pytest.raises(yk.YubiSignError, match="Ed25519"):
        yk.read_card_public_key()
    with pytest.raises(yk.YubiSignError, match="Ed25519"):
        yk._sign_with_piv(b"hello", pid, raw, "tona schema=1 seq=1 version=1.0.0")

    _install_fake_piv_modules(monkeypatch, [1], raw)
    assert yk.read_card_public_key() == raw
    with pytest.raises(yk.YubiSignError, match="does not match"):
        yk._sign_with_piv(b"hello", pid, bytes(32), "tona schema=1 seq=1 version=1.0.0")

    monkeypatch.setattr("getpass.getpass", lambda _prompt: "123456")
    sig_doc = yk._sign_with_piv(b"hello", pid, raw, "tona schema=1 seq=1 version=1.0.0")
    assert len(sig_doc.splitlines()) == 4
