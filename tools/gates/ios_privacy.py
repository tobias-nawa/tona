# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""iOS PrivacyInfo.xcprivacy Required Reason API and Face ID Info.plist validation.

Called by tools/gates/mobile_i18n.py for every iOS target directory under mobile/ios/Sources/
that contains an Info.plist (such as TonaApp and TonaShareExtension).
"""

import plistlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common import tracked_files

IOS_SOURCES_ROOT = Path("mobile/ios/Sources")
IOS_CORE_TARGET = "TonaCore"

USER_DEFAULTS_CATEGORY = "NSPrivacyAccessedAPICategoryUserDefaults"
FILE_TIMESTAMP_CATEGORY = "NSPrivacyAccessedAPICategoryFileTimestamp"
REASON_USER_DEFAULTS_SELF = "CA92.1"
REASON_USER_DEFAULTS_APP_GROUP = "1C8F.1"
REASON_FILE_TIMESTAMP_CONTAINER = "C617.1"

FACE_ID_KEY = "NSFaceIDUsageDescription"
FACE_ID_LOCALES = ("en", "de")

USER_DEFAULTS_STANDARD_RE = re.compile(r"\bUserDefaults\.standard\b|\bUserDefaults\s*=\s*\.standard\b")
USER_DEFAULTS_SUITE_RE = re.compile(r"\bUserDefaults\s*\(\s*suiteName\s*:")
FILE_TIMESTAMP_RE = re.compile(r"(?:\b|\.)(?:contentModificationDateKey|creationDateKey)\b")
IMPORT_LOCAL_AUTH_RE = re.compile(r"^\s*(?:@\w+\s+)*import\s+LocalAuthentication\b", re.MULTILINE)


def _scan_swift_string(src: str, start: int) -> int:
    """Return index just after a single-line or triple-quoted Swift string literal."""
    if src[start : start + 3] == '"""':
        i, n = start + 3, len(src)
        while i < n:
            if src[i] == "\\" and i + 1 < n:
                i += 2
            elif src[i : i + 3] == '"""':
                return i + 3
            else:
                i += 1
        return n
    i, n = start + 1, len(src)
    while i < n:
        if src[i] == "\\" and i + 1 < n:
            i += 2
        elif src[i] == '"':
            return i + 1
        elif src[i] == "\n":
            return i
        else:
            i += 1
    return n


def _strip_swift_comments_and_strings(src: str) -> str:
    """Blank Swift comments and string literals while keeping newlines for line-oriented matching."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        two = src[i : i + 2]
        if two == "//":
            end = src.find("\n", i)
            i = n if end < 0 else end
        elif two == "/*":
            depth, j = 1, i + 2
            while j < n and depth > 0:
                delta = (src[j : j + 2] == "/*") - (src[j : j + 2] == "*/")
                depth += delta
                j += 2 if delta else 1
            out.append("\n" * src.count("\n", i, j) + " ")
            i = j
        elif src[i] == '"':
            stop = _scan_swift_string(src, i)
            out.append("\n" * src.count("\n", i, stop) + " ")
            i = stop
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def _required_privacy_reasons(stripped_sources: list[str]) -> list[tuple[str, str]]:
    """Return ordered (category, reason_code) pairs required by Swift API usage."""
    combined = "\n".join(stripped_sources)
    required: list[tuple[str, str]] = []
    if USER_DEFAULTS_STANDARD_RE.search(combined):
        required.append((USER_DEFAULTS_CATEGORY, REASON_USER_DEFAULTS_SELF))
    if USER_DEFAULTS_SUITE_RE.search(combined):
        required.append((USER_DEFAULTS_CATEGORY, REASON_USER_DEFAULTS_APP_GROUP))
    if FILE_TIMESTAMP_RE.search(combined):
        required.append((FILE_TIMESTAMP_CATEGORY, REASON_FILE_TIMESTAMP_CONTAINER))
    return required


def _parse_plist(path: Path, rel: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse an Apple property list and ensure its top-level value is a dictionary."""
    try:
        data = plistlib.loads(path.read_bytes())
    except (plistlib.InvalidFileException, ValueError, TypeError) as exc:
        return None, [f"{rel}: invalid plist: {exc}"]
    if not isinstance(data, dict):
        return None, [f"{rel}: plist top-level object must be a dictionary"]
    return data, []


def _extract_declared_reasons(manifest: dict[str, Any], rel: str) -> tuple[dict[str, set[str]], list[str]]:
    """Extract declared NSPrivacyAccessedAPIType -> set(reasons) from a parsed PrivacyInfo.xcprivacy."""
    entries = manifest.get("NSPrivacyAccessedAPITypes")
    if not isinstance(entries, list):
        return {}, [f"{rel}: missing or invalid NSPrivacyAccessedAPITypes array"]
    declared: dict[str, set[str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        api_type = entry.get("NSPrivacyAccessedAPIType")
        reasons = entry.get("NSPrivacyAccessedAPITypeReasons")
        if isinstance(api_type, str) and isinstance(reasons, list):
            declared.setdefault(api_type, set()).update(r for r in reasons if isinstance(r, str))
    return declared, []


def _check_privacy_manifest(
    root: Path,
    target_dir: Path,
    target_name: str,
    required: list[tuple[str, str]],
) -> tuple[list[str], int]:
    """Verify <target>/PrivacyInfo.xcprivacy declares every Required Reason API code used."""
    if not required:
        return [], 0
    privacy_rel = (target_dir / "PrivacyInfo.xcprivacy").as_posix()
    privacy_path = root / privacy_rel
    if not privacy_path.is_file():
        codes = ", ".join(code for _, code in required)
        return [f"{privacy_rel}: missing PrivacyInfo.xcprivacy (required codes: {codes})"], 1
    manifest, errs = _parse_plist(privacy_path, privacy_rel)
    if errs or manifest is None:
        return errs, 1
    declared, decl_errs = _extract_declared_reasons(manifest, privacy_rel)
    if decl_errs:
        return decl_errs, 1
    problems: list[str] = []
    for category, reason in required:
        if reason not in declared.get(category, set()):
            problems.append(
                f"{privacy_rel}: missing Required Reason API code {reason!r} under {category} "
                f"(used by Swift sources in {target_name}/{IOS_CORE_TARGET})"
            )
    return problems, 1


def _check_face_id_config(
    root: Path,
    target_dir: Path,
    info_rel: str,
    info_data: dict[str, Any],
    parse_strings: Callable[[str, str], tuple[dict[str, Any], list[str]]],
) -> tuple[list[str], int]:
    """Verify NSFaceIDUsageDescription in Info.plist and en/de InfoPlist.strings for LocalAuthentication."""
    problems: list[str] = []
    checked = 0
    desc = info_data.get(FACE_ID_KEY)
    if not isinstance(desc, str) or not desc.strip():
        problems.append(
            f"{info_rel}: missing or empty {FACE_ID_KEY} (required because target imports LocalAuthentication)"
        )
    for locale in FACE_ID_LOCALES:
        strings_rel = (target_dir / "Resources" / f"{locale}.lproj" / "InfoPlist.strings").as_posix()
        strings_path = root / strings_rel
        if not strings_path.is_file():
            problems.append(f"{strings_rel}: missing InfoPlist.strings for {FACE_ID_KEY}")
            continue
        checked += 1
        entries, errs = parse_strings(strings_rel, strings_path.read_text(encoding="utf-8", errors="replace"))
        if errs:
            problems.extend(errs)
            continue
        entry = entries.get(FACE_ID_KEY)
        if entry is None or not entry.value.strip():
            problems.append(f"{strings_rel}: missing or empty {FACE_ID_KEY} localization")
    return problems, checked


def check_ios_targets(
    root: Path,
    swift_files: list[str],
    parse_strings: Callable[[str, str], tuple[dict[str, Any], list[str]]],
) -> tuple[list[str], int]:
    """Validate PrivacyInfo.xcprivacy and Face ID plist keys for every iOS target under mobile/ios/Sources/."""
    target_plists = [
        rel
        for rel in tracked_files((".plist",))
        if len(Path(rel).parts) == 5
        and Path(rel).parts[:3] == IOS_SOURCES_ROOT.parts
        and Path(rel).name == "Info.plist"
    ]
    if not target_plists:
        return [], 0

    stripped_by_target: dict[str, list[str]] = {}
    for rel in swift_files:
        parts = Path(rel).parts
        if len(parts) < 5 or parts[:3] != IOS_SOURCES_ROOT.parts:
            continue
        raw = (root / rel).read_text(encoding="utf-8", errors="replace")
        stripped_by_target.setdefault(parts[3], []).append(_strip_swift_comments_and_strings(raw))

    core_sources = stripped_by_target.get(IOS_CORE_TARGET, [])
    problems: list[str] = []
    checked = 0
    for info_rel in sorted(target_plists):
        target_name = Path(info_rel).parts[3]
        target_dir = IOS_SOURCES_ROOT / target_name
        target_sources = stripped_by_target.get(target_name, [])
        combined = target_sources + (core_sources if target_name != IOS_CORE_TARGET else [])

        required = _required_privacy_reasons(combined)
        p_probs, p_checked = _check_privacy_manifest(root, target_dir, target_name, required)
        problems.extend(p_probs)
        checked += p_checked

        checked += 1
        info_data, info_errs = _parse_plist(root / info_rel, info_rel)
        if info_errs or info_data is None:
            problems.extend(info_errs)
            continue
        if any(IMPORT_LOCAL_AUTH_RE.search(src) for src in target_sources):
            f_probs, f_checked = _check_face_id_config(root, target_dir, info_rel, info_data, parse_strings)
            problems.extend(f_probs)
            checked += f_checked
    return problems, checked
