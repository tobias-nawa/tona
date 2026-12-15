#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Upload a signed Android App Bundle (.aab) to Google Play via Android Publisher API v3.

Uses an OAuth 2.0 bearer token minted via GCP Workload Identity Federation (OIDC)
and passed through an environment variable (default: PLAY_ACCESS_TOKEN) so the token
never appears on the process command line.

    PLAY_ACCESS_TOKEN=... python3 -I scripts/play-upload.py \
        --package com.tobiasnawa.tona.mobile \
        --aab tona-1.0.0-android.aab \
        --track internal \
        --release-name 1.0.0
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

API_BASE = "https://androidpublisher.googleapis.com"
VALID_TRACKS = ("internal", "alpha", "beta", "production")
VALID_STATUSES = ("completed", "draft", "halted", "inProgress")
TIMEOUT_S = 120


class PlayApiError(RuntimeError):
    """Raised when the Google Play Android Developer API returns an error."""


def _origin(url: str) -> tuple[str, str, int | None]:
    p = urllib.parse.urlsplit(url)
    scheme = p.scheme.lower()
    port = p.port if p.port is not None else (443 if scheme == "https" else 80 if scheme == "http" else None)
    return scheme, (p.hostname or "").lower(), port


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses HTTPS downgrades and strips Authorization/Cookie/x-api-key on cross-origin redirects."""

    def redirect_request(self, req, *args):  # args: fp, code, msg, headers, newurl
        fp, code, msg, headers, newurl = args
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        old_origin, new_origin = _origin(req.full_url), _origin(resolved)
        if new_origin[0] not in ("http", "https") or (old_origin[0] == "https" and new_origin[0] != "https"):
            raise urllib.error.HTTPError(resolved, code, f"refused redirect to {new_origin[0]}", headers, fp)
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is not None and old_origin != new_origin:
            for hdrs in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdrs if k.lower() in ("authorization", "cookie", "x-api-key")]:
                    del hdrs[key]
        return new_req


def _open_url(req: urllib.request.Request, timeout: int):
    return urllib.request.build_opener(_SameOriginAuthRedirectHandler()).open(req, timeout=timeout)


def _request_json(
    method: str,
    url: str,
    token: str,
    body: bytes | None = None,
    content_type: str = "application/json",
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    if body is not None:
        headers["Content-Type"] = content_type
        headers["Content-Length"] = str(len(body))
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _open_url(req, timeout=TIMEOUT_S) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise PlayApiError(f"{method} {url} failed with HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise PlayApiError(f"{method} {url} failed: {exc.reason}") from None
    if not raw:
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise PlayApiError(f"{method} {url} returned invalid JSON: {exc}") from None
    if not isinstance(parsed, dict):
        raise PlayApiError(f"{method} {url} returned unexpected JSON payload")
    return parsed


def _cleanup_edit(api_base: str, package: str, edit_id: str, token: str) -> None:
    url = f"{api_base}/androidpublisher/v3/applications/{package}/edits/{edit_id}"
    with contextlib.suppress(PlayApiError):
        _request_json("DELETE", url, token)


def upload_bundle(
    package: str,
    aab_path: Path,
    token: str,
    track: str = "internal",
    release_status: str = "completed",
    release_name: str = "",
) -> dict[str, Any]:
    """Create a Play edit, upload the AAB, assign it to a track, and commit."""
    if not aab_path.is_file() or aab_path.stat().st_size == 0:
        raise PlayApiError(f"AAB file missing or empty: {aab_path}")
    base = API_BASE.rstrip("/")
    pkg = urllib.parse.quote(package, safe="")
    edits_url = f"{base}/androidpublisher/v3/applications/{pkg}/edits"

    edit = _request_json("POST", edits_url, token, body=b"{}")
    edit_id = str(edit.get("id", "")).strip()
    if not edit_id:
        raise PlayApiError("edits.insert response did not include an edit id")

    eid = urllib.parse.quote(edit_id, safe="")
    try:
        upload_url = f"{base}/upload/androidpublisher/v3/applications/{pkg}/edits/{eid}/bundles?uploadType=media"
        bundle = _request_json(
            "POST",
            upload_url,
            token,
            body=aab_path.read_bytes(),
            content_type="application/octet-stream",
        )
        version_code = bundle.get("versionCode")
        if version_code is None:
            raise PlayApiError("edits.bundles.upload response did not include versionCode")

        release_entry: dict[str, Any] = {
            "versionCodes": [str(version_code)],
            "status": release_status,
        }
        if release_name:
            release_entry["name"] = release_name

        track_url = f"{edits_url}/{eid}/tracks/{urllib.parse.quote(track, safe='')}"
        track_body = json.dumps({"track": track, "releases": [release_entry]}).encode("utf-8")
        _request_json("PUT", track_url, token, body=track_body)

        commit_url = f"{edits_url}/{eid}:commit"
        _request_json("POST", commit_url, token, body=b"{}")
    except Exception:
        _cleanup_edit(base, pkg, eid, token)
        raise

    return {
        "package": package,
        "edit_id": edit_id,
        "version_code": version_code,
        "track": track,
        "status": release_status,
        "sha256": bundle.get("sha256", ""),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True, help="Android applicationId (e.g. com.tobiasnawa.tona.mobile)")
    parser.add_argument("--aab", required=True, type=Path, help="Path to signed Android App Bundle (.aab)")
    parser.add_argument("--track", default="internal", choices=VALID_TRACKS, help="Google Play release track")
    parser.add_argument(
        "--release-status",
        default="completed",
        choices=VALID_STATUSES,
        help="Google Play track release status",
    )
    parser.add_argument("--release-name", default="", help="Optional release display name (e.g. 1.0.0)")
    parser.add_argument(
        "--token-env",
        default="PLAY_ACCESS_TOKEN",
        help="Environment variable holding the OAuth 2.0 bearer token",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments and AAB without calling the API")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.aab.is_file() or args.aab.stat().st_size == 0:
        print(f"play-upload: AAB file missing or empty: {args.aab}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(
            f"play-upload: dry-run ok (package={args.package}, aab={args.aab.name}, "
            f"track={args.track}, status={args.release_status})"
        )
        return 0
    token = os.environ.get(args.token_env, "").strip()
    if not token:
        print(f"play-upload: OAuth access token env var {args.token_env} is empty", file=sys.stderr)
        return 1
    try:
        result = upload_bundle(
            package=args.package,
            aab_path=args.aab,
            token=token,
            track=args.track,
            release_status=args.release_status,
            release_name=args.release_name,
        )
    except PlayApiError as exc:
        print(f"play-upload: {exc}", file=sys.stderr)
        return 1
    print(
        f"play-upload: uploaded {args.aab.name} to {result['package']} "
        f"(track={result['track']}, versionCode={result['version_code']}, status={result['status']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
