#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Fetches a pinned model from toolchain/models.toml into work/models/<name>/ and verifies the SHA-256.

Existing files (e.g. from another engine's model directory) are linked after verification instead of downloaded:
  tools/get_model.py coder-iq1_m --from /path/to/models/coder-IQ1_M
Otherwise a download from Hugging Face with resume (.part). Standard library only.
  tools/get_model.py --list   catalog as JSON (for tona setup): title, kind, size and presence per entry
  tools/get_model.py mini | mini-ornith | mini-bolt | mini-qwen4 | mini-inkling | mini-ministral | mini-bienenelfe
      builds a mini model from the committed header (no download)
"""

import argparse
import hashlib
import json
import os
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHUNK = 16 << 20
# name -> header in data/mini-models/
MINI_HEADERS = {"mini": "coder", "mini-ornith": "ornith", "mini-bolt": "bolt", "mini-qwen4": "qwen4",
                "mini-inkling": "inkling", "mini-ministral": "ministral", "mini-bienenelfe": "kolibri"}  # fmt: skip


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def disk_name(want: dict) -> str:
    """Name on disk: save_as renames a file that comes from another repository (the split loader needs the prefix of
    part 1, engine/gguf/gguf.cpp)."""
    return want.get("save_as") or Path(want["path"]).name


def pinned(m: dict) -> bool:
    """Every file has a repository and a full commit hash; an entry written before its upload carries UNPUBLISHED."""
    for want in m["files"]:
        repo, rev = want.get("repo", m.get("repo", "")), want.get("revision", m.get("revision", ""))
        if "/" not in repo or len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            return False
    return True


def verified(path: Path, want: dict, mark: Path) -> bool:
    """Verification mark next to the name on disk (never in the source directory): size, mtime and hash. Saves
    re-hashing ~30 GB."""
    st = path.stat()
    if mark.exists():
        m = json.loads(mark.read_text())
        if m == {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": want["sha256"]}:
            return True
    if st.st_size != want["size"]:
        return False
    print(f"  verifying SHA-256 of {path.name} ...", file=sys.stderr)
    if sha256_file(path) != want["sha256"]:
        return False
    mark.write_text(json.dumps({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": want["sha256"]}))
    return True


LICENCE_NAMES = ("LICENSE", "LICENSE.md", "LICENSE.txt")
LICENCE_FILE = "TONA-LICENCE.txt"  # same name and layout as installer/core/release/licence.h


def gated_message(page: str, status: int, token_given: bool) -> str:
    """What the user does when the hub refuses a download (same words as installer/core/release/licence.cpp)."""
    text = (
        f"Hugging Face refused the download (HTTP {status}): the repository is gated or private. "
        f"Tona never accepts a licence for you. Open {page}, read the terms and accept them there, signed in to your "
        "account. Then create an access token at https://huggingface.co/settings/tokens, set it as HF_TOKEN and "
        "start the download again."
    )
    if token_given:
        text += (
            " The token you set was refused or has no access: check that it is valid and belongs to the account "
            "that accepted the terms."
        )
    return text


def licence_of(name: str, m: dict) -> tuple[str, str, str, str]:
    """Name, link, condition and text source: the offer card, else the catalog line and the hub page."""
    card = json.loads((REPO / "data/modeldb/offer.json").read_text())["models"].get(name, {}).get("license", {})
    if card.get("name"):
        return card["name"], card["url"], card.get("licence_note", ""), card.get("text_url", "")
    return (m.get("license", "").split(" (")[0] or "not stated", f"https://huggingface.co/{m['repo']}", "", "")


def licence_lines(info: tuple[str, ...]) -> list[str]:
    name, url, note = info[:3]
    return [f"Licence: {name}", f"Text: {url}"] + ([f"Condition: {note}"] if note else [])


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, (parsed.hostname or "").lower(), port


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses HTTPS downgrades and strips Authorization/Cookie/x-api-key on cross-origin redirects."""

    def redirect_request(self, req, *args):  # args: fp, code, msg, headers, newurl
        fp, code, _msg, headers, newurl = args
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        old_origin = _origin(req.full_url)
        try:
            new_origin = _origin(resolved)
        except ValueError as err:
            raise urllib.error.HTTPError(resolved, code, f"invalid redirect URL: {err}", headers, fp) from None
        if new_origin[0] not in ("http", "https") or (old_origin[0] == "https" and new_origin[0] != "https"):
            raise urllib.error.HTTPError(
                resolved, code, f"refused redirect from {old_origin[0]} to {new_origin[0]}", headers, fp
            )
        new_req = super().redirect_request(req, fp, code, _msg, headers, resolved)
        if new_req is not None and old_origin != new_origin:
            for hdrs in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdrs if k.lower() in ("authorization", "cookie", "x-api-key")]:
                    del hdrs[key]
        return new_req


def _safe_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_SameOriginAuthRedirectHandler())


def _open_url(req: urllib.request.Request, timeout: int):
    return _safe_opener().open(req, timeout=timeout)


def licence_text(url: str, token: str = "") -> str | None:
    """The text at url, control characters removed; "" when there is none, None when nobody answered."""
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with _open_url(req, timeout=30) as r:
            body = r.read(256 * 1024 + 1)
    except urllib.error.HTTPError:
        return ""
    except OSError:
        return None
    if not 0 < len(body) <= 256 * 1024:
        return ""
    return "".join(c for c in body.decode("utf-8", "replace") if c >= " " or c in "\n\t")


def store_licence(m: dict, out: Path, info: tuple[str, ...], base: str = "https://huggingface.co") -> None:
    """TONA-LICENCE.txt next to the files: name, link and the licence text: the hub's LICENSE file when the revision
    has one, else the text of the source recorded for the rights holder (another origin: no token goes there)."""
    target = out / LICENCE_FILE
    if target.exists():
        return
    sources = [
        (f"{base}/{m['repo']}/resolve/{m['revision']}/{n}", os.environ.get("HF_TOKEN", "")) for n in LICENCE_NAMES
    ]
    if len(info) > 3 and info[3]:
        sources.append((info[3], ""))
    text = ""
    for url, token in sources:
        got = licence_text(url, token)
        if got is None:
            return  # no answer: try again next time
        if got:
            text = got
            break
    note = text or "\nThe repository has no licence file at this revision. Read the licence at the link above.\n"
    target.write_text("\n".join(licence_lines(info)) + "\n\n" + note.strip("\n") + "\n")


def announce_licence(info: tuple[str, ...], out: Path, m: dict) -> None:
    """The licence goes to the screen before the first byte of a download."""
    if not present(out, m):
        print("\n".join(licence_lines(info)), file=sys.stderr)


def _build_download_request(url: str, have: int, token: str | None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def _open_download(url: str, part: Path, have: int, token: str | None):
    req = _build_download_request(url, have, token)
    try:
        return _open_url(req, timeout=60), have
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:
            e.close()
            part.unlink(missing_ok=True)
            req = _build_download_request(url, 0, token)
            try:
                return _open_url(req, timeout=60), 0
            except urllib.error.HTTPError as retry_err:
                e = retry_err
        if e.code in (401, 403):
            repo = url.removeprefix("https://huggingface.co/").split("/resolve/")[0]
            sys.exit(gated_message(f"https://huggingface.co/{repo}", e.code, bool(token)))
        raise e


def download(url: str, dest: Path, want: dict) -> None:
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > want["size"]:
        part.unlink(missing_ok=True)
        have = 0
    if not (part.exists() and have == want["size"]):
        token = os.environ.get("HF_TOKEN")
        r, have = _open_download(url, part, have, token)
        with r, open(part, "ab") as f:
            if have and r.status != 206:
                f.truncate(0)
                have = 0
            n = have
            while b := r.read(CHUNK):
                f.write(b)
                n += len(b)
                print(f"\r  {dest.name}: {n / 1e9:.1f} / {want['size'] / 1e9:.1f} GB", end="", file=sys.stderr)
        print(file=sys.stderr)
    got_size = part.stat().st_size
    if got_size != want["size"]:
        part.unlink(missing_ok=True)
        sys.exit(f"{dest.name}: size {got_size} instead of {want['size']}")
    print(f"  verifying SHA-256 of {dest.name} ...", file=sys.stderr)
    if sha256_file(part) != want["sha256"]:
        part.unlink(missing_ok=True)
        sys.exit(f"{dest.name}: SHA-256 mismatch")
    part.replace(dest)
    st = dest.stat()
    dest.with_name(dest.name + ".sha256ok").write_text(
        json.dumps({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": want["sha256"]})
    )


def present(out: Path, m: dict) -> bool:
    """All files present with a valid verification mark (without re-hashing)."""
    for want in m["files"]:
        dest = out / disk_name(want)
        mark = out / (dest.name + ".sha256ok")
        if not dest.exists() or not mark.exists():
            return False
        st = dest.resolve().stat()
        if json.loads(mark.read_text()) != {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": want["sha256"]}:
            return False
    return True


def entry_dir(dest: Path, name: str, models: dict) -> Path:
    """Folder on disk: companion mmproj files sit inside their parent model's folder so tona-server finds them."""
    if models[name].get("kind") == "mmproj":
        for mid, m in models.items():
            if isinstance(m, dict) and m.get("mmproj") == name:
                return dest / mid
    return dest / name


def catalog(models: dict, dest: Path) -> list:
    return [
        {
            "id": k,
            "title": m["title"],
            "kind": m.get("kind", "model"),
            "tested": m.get("tested", False),
            "license": m.get("license", ""),
            "quality": m.get("quality", ""),
            "first_file": disk_name(m["files"][0]),
            "size_gb": sum(f["size"] for f in m["files"]) / 1e9,
            "present": present(entry_dir(dest, k, models), m),
        }
        for k, m in models.items()
    ]


def get_mini(name: str, dest: Path) -> int:
    """Random weights around the real header: building a mini model needs no big model (docs/contribute/testing.md)."""
    sys.path.insert(0, str(REPO / "tools"))
    import make_mini_model

    header = REPO / "data" / "mini-models" / f"{MINI_HEADERS[name]}.header.gguf.xz"
    make_mini_model.build_from_header(str(header), str(dest / name), 1, False)
    print(dest / name / (name + ".gguf"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--list", action="store_true", help="print the catalog as JSON")
    ap.add_argument("--from", dest="src", help="directory with existing files (they are linked)")
    ap.add_argument("--dest", default=str(REPO / "work" / "models"))
    a = ap.parse_args()
    models = tomllib.loads((REPO / "toolchain" / "models.toml").read_text())
    if a.list:
        print(json.dumps(catalog(models, Path(a.dest))))
        return 0
    if a.name in MINI_HEADERS:
        return get_mini(a.name, Path(a.dest))
    if a.name not in models:
        sys.exit(f"unknown: {a.name}; available: {', '.join(models)}")
    m = models[a.name]
    if not pinned(m):
        sys.exit(f"{a.name}: not published yet (no pinned repository and revision in toolchain/models.toml)")
    out = entry_dir(Path(a.dest), a.name, models)
    out.mkdir(parents=True, exist_ok=True)
    info = licence_of(a.name, m)
    announce_licence(info, out, m)
    for want in m["files"]:
        fname = disk_name(want)
        dest = out / fname
        mark = out / (fname + ".sha256ok")
        if dest.exists() and verified(dest.resolve(), want, mark):
            print(f"ok      {fname}", file=sys.stderr)
            continue
        # an existing download may carry the name on disk or the name in its repository
        found = [p for n in (fname, Path(want["path"]).name) if a.src and (p := Path(a.src).expanduser() / n).exists()]
        if found:
            src = found[0].resolve()
            if not verified(src, want, mark):
                sys.exit(f"{src}: checksum does not match the pinned revision")
            if dest.is_symlink() or dest.exists():
                dest.unlink()
            dest.symlink_to(src)
            print(f"linked  {fname} -> {src}", file=sys.stderr)
            continue
        repo, rev = want.get("repo", m["repo"]), want.get("revision", m["revision"])
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{want['path']}"
        print(f"fetching {fname} ({want['size'] / 1e9:.1f} GB)", file=sys.stderr)
        download(url, dest, want)
    store_licence(m, out, info)
    print(out / disk_name(m["files"][0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
