# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Mobile localization gate: key parity, duplicates, empty values, and format placeholders for iOS and Android.

Usage: mobile_i18n.py

Checks every tracked localization bundle under mobile/:
- iOS: `*.strings` under `mobile/ios/**/<locale>.lproj/` compared against `en.lproj/`, plus key and placeholder
  parity for `Localizable.strings` between `TonaApp` and `TonaCore`.
- Android: `strings.xml` under `mobile/android/**/res/values-*/` compared against `res/values/` (respecting
  `translatable="false"` on base entries).

Each file is checked for syntax validity, duplicate keys, and empty values. Each translation is checked against its
base locale for missing keys, extra keys, and placeholder parity (`%@`, `%d`, `%lld`, `%1$s`, `%1$d`, `{name}`).
"""

import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common import fail_if_empty, repo_root, report, tracked_files

PRINTF_SPEC_RE = re.compile(
    r"%%|%(?:(?P<pos>[1-9]\d*)\$)?[-+#0 ]*(?:\d+)?(?:\.\d+)?(?:hh|h|ll|l|j|z|t|L)?[@diuoxXfFeEgGaAcsp]"
)
BRACE_SPEC_RE = re.compile(r"(?<!\{)\{[a-zA-Z_][a-zA-Z0-9_]*\}(?!\})")
IOS_MIRRORED_BUNDLES = (
    Path("mobile/ios/Sources/TonaApp/Resources"),
    Path("mobile/ios/Sources/TonaCore/Resources"),
)
IOS_MIRRORED_FILE = "Localizable.strings"


@dataclass
class Entry:
    key: str
    value: str
    translatable: bool = True


def _extract_placeholders(text: str) -> tuple[list[str], Counter[str], Counter[str]]:
    """Return (ordered non-positional printf specs, positional printf counts, named brace placeholder counts)."""
    ordered: list[str] = []
    positional: Counter[str] = Counter()
    for m in PRINTF_SPEC_RE.finditer(text):
        tok = m.group(0)
        if tok == "%%":
            continue
        if m.group("pos"):
            positional[tok] += 1
        else:
            ordered.append(tok)
    braces = Counter(BRACE_SPEC_RE.findall(text))
    return ordered, positional, braces


def _read_strings_quoted(text: str, start: int) -> tuple[str, int, int] | None:
    """Read an Apple .strings double-quoted literal starting at `start`; return (raw_value, end_idx, newlines)."""
    i, n = start + 1, len(text)
    buf: list[str] = []
    nl = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "\n":
                nl += 1
            buf.append(ch + nxt)
            i += 2
            continue
        if ch == '"':
            return "".join(buf), i + 1, nl
        if ch == "\n":
            nl += 1
        buf.append(ch)
        i += 1
    return None


def _tokenize_ios_strings(rel: str, text: str) -> tuple[list[tuple[str, str, int]], list[str]]:
    """Tokenize Apple .strings text into ('STR'|'EQ'|'SEMI', value, line) tokens and syntax errors."""
    tokens: list[tuple[str, str, int]] = []
    problems: list[str] = []
    i, n, line = 0, len(text), 1
    while i < n:
        ch, two = text[i], text[i : i + 2]
        if ch in " \t\r\n":
            line += ch == "\n"
            i += 1
        elif two == "//":
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif two == "/*":
            end = text.find("*/", i + 2)
            if end < 0:
                problems.append(f"{rel}:{line}: unterminated block comment")
                break
            line += text.count("\n", i, end + 2)
            i = end + 2
        elif ch == '"':
            res = _read_strings_quoted(text, i)
            if res is None:
                problems.append(f"{rel}:{line}: unterminated string literal")
                break
            val, i, nl = res
            tokens.append(("STR", val, line))
            line += nl
        elif ch == "=":
            tokens.append(("EQ", "=", line))
            i += 1
        elif ch == ";":
            tokens.append(("SEMI", ";", line))
            i += 1
        else:
            problems.append(f"{rel}:{line}: unexpected character {ch!r}")
            break
    return tokens, problems


def parse_ios_strings(rel: str, text: str) -> tuple[dict[str, Entry], list[str]]:
    """Parse an Apple .strings file into key -> Entry and a list of structural/duplicate/empty problems."""
    tokens, problems = _tokenize_ios_strings(rel, text.lstrip("\ufeff"))
    if problems:
        return {}, problems
    entries: dict[str, Entry] = {}
    idx, count = 0, len(tokens)
    while idx < count:
        if idx + 3 >= count or [tokens[idx + k][0] for k in range(4)] != ["STR", "EQ", "STR", "SEMI"]:
            problems.append(f'{rel}:{tokens[idx][2]}: expected \'"key" = "value";\' entry')
            break
        key, key_line = tokens[idx][1], tokens[idx][2]
        val = tokens[idx + 2][1]
        idx += 4
        if not key.strip():
            problems.append(f"{rel}:{key_line}: empty localization key")
            continue
        if key in entries:
            problems.append(f"{rel}:{key_line}: duplicate key {key!r}")
        if not val.strip():
            problems.append(f"{rel}:{key_line}: empty value for key {key!r}")
        entries[key] = Entry(key=key, value=val)
    return entries, problems


def parse_android_xml(rel: str, text: str) -> tuple[dict[str, Entry], list[str]]:
    """Parse an Android strings.xml file into name -> Entry and a list of structural/duplicate/empty problems."""
    problems: list[str] = []
    try:
        root = ET.fromstring(text.lstrip("\ufeff"))
    except ET.ParseError as exc:
        return {}, [f"{rel}: invalid XML: {exc}"]
    entries: dict[str, Entry] = {}
    for elem in root.findall("string"):
        key = elem.attrib.get("name", "")
        if not key.strip():
            problems.append(f"{rel}: <string> element missing name attribute")
            continue
        val = "".join(elem.itertext())
        translatable = elem.attrib.get("translatable", "true").strip().lower() != "false"
        if key in entries:
            problems.append(f"{rel}: duplicate key {key!r}")
        if not val.strip():
            problems.append(f"{rel}: empty value for key {key!r}")
        entries[key] = Entry(key=key, value=val, translatable=translatable)
    return entries, problems


def _compare_catalogs(base_rel: str, base: dict[str, Entry], target_rel: str, target: dict[str, Entry]) -> list[str]:
    """Compare a translated catalog against its base catalog for missing/extra keys and format parity."""
    problems: list[str] = []
    for key in sorted(base):
        if base[key].translatable and key not in target:
            problems.append(f"{target_rel}: missing key {key!r} (present in {base_rel})")
    for key in sorted(target):
        if key not in base:
            problems.append(f"{target_rel}: extra key {key!r} (not in {base_rel})")
    for key in sorted(set(base) & set(target)):
        base_ph = _extract_placeholders(base[key].value)
        target_ph = _extract_placeholders(target[key].value)
        if base_ph != target_ph:
            problems.append(
                f"{target_rel}: format placeholder mismatch for key {key!r} (base {base_ph} != translation {target_ph})"
            )
    return problems


def _check_ios_locale(
    root: Path,
    bundle_dir: Path,
    locale: str,
    base_files: dict[str, str],
    parsed_base: dict[str, dict[str, Entry]],
    loc_files: dict[str, str],
) -> tuple[list[str], int, dict[str, tuple[str, dict[str, Entry]]]]:
    """Check one non-English iOS .lproj directory against en.lproj."""
    problems: list[str] = []
    parsed_loc: dict[str, tuple[str, dict[str, Entry]]] = {}
    checked = 0
    for fname in sorted(set(base_files) - set(loc_files)):
        problems.append(f"{(bundle_dir / f'{locale}.lproj' / fname).as_posix()}: missing localization file")
    for fname in sorted(set(loc_files) - set(base_files)):
        problems.append(f"{loc_files[fname]}: extra localization file not in en.lproj")
    for fname in sorted(set(base_files) & set(loc_files)):
        rel = loc_files[fname]
        checked += 1
        entries, errs = parse_ios_strings(rel, (root / rel).read_text(encoding="utf-8", errors="replace"))
        problems += errs
        if not errs:
            parsed_loc[fname] = (rel, entries)
            problems += _compare_catalogs(base_files[fname], parsed_base[fname], rel, entries)
    return problems, checked, parsed_loc


def _check_ios_mirrored_bundles(
    bundles: dict[Path, dict[str, dict[str, str]]],
    parsed_all: dict[Path, dict[str, dict[str, tuple[str, dict[str, Entry]]]]],
) -> list[str]:
    """Enforce key and format-specifier parity for Localizable.strings between TonaApp and TonaCore."""
    app_dir, core_dir = IOS_MIRRORED_BUNDLES
    if app_dir not in bundles and core_dir not in bundles:
        return []
    if app_dir not in bundles:
        return [f"{app_dir.as_posix()}: missing mirrored localization bundle (present in {core_dir.as_posix()})"]
    if core_dir not in bundles:
        return [f"{core_dir.as_posix()}: missing mirrored localization bundle (present in {app_dir.as_posix()})"]

    problems: list[str] = []
    app_locales, core_locales = bundles[app_dir], bundles[core_dir]
    for locale in sorted(set(app_locales) | set(core_locales)):
        app_has = IOS_MIRRORED_FILE in app_locales.get(locale, {})
        core_has = IOS_MIRRORED_FILE in core_locales.get(locale, {})
        if app_has and not core_has:
            missing = (core_dir / f"{locale}.lproj" / IOS_MIRRORED_FILE).as_posix()
            problems.append(f"{missing}: missing mirrored localization file (present in {app_dir.as_posix()})")
            continue
        if core_has and not app_has:
            missing = (app_dir / f"{locale}.lproj" / IOS_MIRRORED_FILE).as_posix()
            problems.append(f"{missing}: missing mirrored localization file (present in {core_dir.as_posix()})")
            continue
        app_entry = parsed_all.get(app_dir, {}).get(locale, {}).get(IOS_MIRRORED_FILE)
        core_entry = parsed_all.get(core_dir, {}).get(locale, {}).get(IOS_MIRRORED_FILE)
        if app_entry and core_entry:
            problems += _compare_catalogs(app_entry[0], app_entry[1], core_entry[0], core_entry[1])
    return problems


def _check_ios_bundles(root: Path, paths: list[str]) -> tuple[list[str], int]:
    """Group tracked iOS .strings files by Resources directory and validate every locale against en.lproj."""
    bundles: dict[Path, dict[str, dict[str, str]]] = {}
    for rel in paths:
        p = Path(rel)
        if len(p.parts) < 3 or not p.parent.name.endswith(".lproj"):
            continue
        bundle_dir = p.parent.parent
        locale = p.parent.name.removesuffix(".lproj")
        bundles.setdefault(bundle_dir, {}).setdefault(locale, {})[p.name] = rel

    problems: list[str] = []
    parsed_all: dict[Path, dict[str, dict[str, tuple[str, dict[str, Entry]]]]] = {}
    checked = 0
    for bundle_dir, locales in sorted(bundles.items()):
        if "en" not in locales:
            problems.append(f"{bundle_dir.as_posix()}: missing base locale directory en.lproj")
            continue
        base_files = locales["en"]
        parsed_base: dict[str, dict[str, Entry]] = {}
        for fname, rel in sorted(base_files.items()):
            checked += 1
            entries, errs = parse_ios_strings(rel, (root / rel).read_text(encoding="utf-8", errors="replace"))
            problems += errs
            parsed_base[fname] = entries
            if not errs:
                parsed_all.setdefault(bundle_dir, {}).setdefault("en", {})[fname] = (rel, entries)
        for locale, loc_files in sorted(locales.items()):
            if locale == "en":
                continue
            loc_probs, loc_checked, parsed_loc = _check_ios_locale(
                root, bundle_dir, locale, base_files, parsed_base, loc_files
            )
            problems += loc_probs
            checked += loc_checked
            parsed_all.setdefault(bundle_dir, {})[locale] = parsed_loc
    problems += _check_ios_mirrored_bundles(bundles, parsed_all)
    return problems, checked


def _check_android_bundles(root: Path, paths: list[str]) -> tuple[list[str], int]:
    """Group tracked Android strings.xml files by res/ directory and validate every values-* locale against values/."""
    bundles: dict[Path, dict[str, str]] = {}
    for rel in paths:
        p = Path(rel)
        if p.name != "strings.xml" or not (p.parent.name == "values" or p.parent.name.startswith("values-")):
            continue
        bundles.setdefault(p.parent.parent, {})[p.parent.name] = rel

    problems: list[str] = []
    checked = 0
    for res_dir, folders in sorted(bundles.items()):
        if "values" not in folders:
            problems.append(f"{res_dir.as_posix()}: missing base values/strings.xml")
            continue
        base_rel = folders["values"]
        checked += 1
        base_entries, errs = parse_android_xml(
            base_rel, (root / base_rel).read_text(encoding="utf-8", errors="replace")
        )
        problems += errs
        for folder, rel in sorted(folders.items()):
            if folder == "values":
                continue
            checked += 1
            entries, loc_errs = parse_android_xml(rel, (root / rel).read_text(encoding="utf-8", errors="replace"))
            problems += loc_errs
            if not errs and not loc_errs:
                problems += _compare_catalogs(base_rel, base_entries, rel, entries)
    return problems, checked


def check_repo(root: Path) -> tuple[list[str], int]:
    """Validate all tracked iOS and Android localization files under root/mobile/."""
    ios_files = [f for f in tracked_files((".strings",)) if f.startswith("mobile/ios/")]
    android_files = [f for f in tracked_files(("strings.xml",)) if f.startswith("mobile/android/")]
    fail_if_empty(ios_files + android_files, "mobile-i18n")
    ios_problems, ios_checked = _check_ios_bundles(root, ios_files)
    android_problems, android_checked = _check_android_bundles(root, android_files)
    return ios_problems + android_problems, ios_checked + android_checked


def main() -> int:
    root = repo_root()
    problems, checked = check_repo(root)
    return report(
        "mobile-i18n",
        problems,
        checked,
        "Keep iOS .strings and Android strings.xml keys, values, and format placeholders in sync across locales.",
    )


if __name__ == "__main__":
    sys.exit(main())
