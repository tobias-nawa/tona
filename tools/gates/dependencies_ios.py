# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""iOS dependency parsers for tools/gates/dependencies.py (Package.swift and XcodeGen project.yml)."""

import re

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

SHA40 = re.compile(r"^[0-9a-f]{40}$")
TAG = re.compile(r"^v?\d+(\.\d+)+([-.][0-9A-Za-z]+)*$")
SWIFT_PACKAGE_CALL = re.compile(r"\.package\s*\(")
SWIFT_URL_ARG = re.compile(r'\burl\s*:\s*"([^"\n]+)"')
SWIFT_ID_ARG = re.compile(r'\bid\s*:\s*"([^"\n]+)"')
SWIFT_REMOTE_KEY = re.compile(r"\b(?:url|id)\s*:")
SWIFT_EXACT_ARG = re.compile(r'(?:\bexact\s*:\s*|\.exact\s*\(\s*)"([^"\n]+)"')
SWIFT_REV_ARG = re.compile(r'(?:\brevision\s*:\s*|\.revision\s*\(\s*)"([^"\n]+)"')
SWIFT_FLOATING_ARG = re.compile(r"\b(?:from|branch|upToNextMajor|upToNextMinor)\s*:|\.\.(?:<|\.)")
XCODEGEN_FLOATING_KEYS = frozenset(
    {"from", "branch", "majorVersion", "minorVersion", "minVersion", "maxVersion", "version"}
)


def _normalize_repo_url(url: str) -> str:
    cleaned = url.strip()
    if cleaned.startswith(("http://", "https://")):
        cleaned = re.sub(r"^https?://[^/]+/", "", cleaned)
    elif ":" in cleaned and "@" in cleaned.split(":", 1)[0]:
        cleaned = cleaned.split(":", 1)[1]
    return cleaned.removesuffix(".git").strip("/")


def _scan_swift_string(text: str, start: int) -> int:
    """Return index just after a Swift string literal starting at `start` (`\"`, `\"\"\"`, or `#\"...\"#`)."""
    n = len(text)
    hashes = 0
    i = start
    while i < n and text[i] == "#":
        hashes += 1
        i += 1
    if i >= n or text[i] != '"':
        return start + 1
    triple = text.startswith('"""', i)
    delim = ('"""' if triple else '"') + ("#" * hashes)
    i += 3 if triple else 1
    esc = "\\" + ("#" * hashes)
    while i < n:
        if text.startswith(esc, i) and i + len(esc) < n:
            i += len(esc) + 1
            continue
        if text.startswith(delim, i):
            return i + len(delim)
        i += 1
    return n


def _skip_nested_block_comment(text: str, start: int) -> int:
    """Skip a Swift nested block comment `/* ... */` starting at `start`."""
    depth = 1
    i = start + 2
    n = len(text)
    while i < n and depth > 0:
        if text.startswith("/*", i):
            depth += 1
            i += 2
        elif text.startswith("*/", i):
            depth -= 1
            i += 2
        else:
            i += 1
    return i


def _strip_swift_comments(text: str) -> str:
    """Strip Swift `//` and nested `/* ... */` comments outside string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or (ch == "#" and i + 1 < n and text[i + 1] in ('"', "#")):
            end = _scan_swift_string(text, i)
            out.append(text[i:end])
            i = end
        elif text.startswith("//", i):
            nl = text.find("\n", i)
            if nl == -1:
                break
            i = nl
        elif text.startswith("/*", i):
            out.append(" ")
            i = _skip_nested_block_comment(text, i)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _scan_swift_paren(text: str, open_idx: int) -> int:
    """Return index of matching ')' for '(' at `open_idx`, skipping Swift string literals and nested parens."""
    depth = 1
    i = open_idx + 1
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == '"' or (ch == "#" and i + 1 < n and text[i + 1] in ('"', "#")):
            i = _scan_swift_string(text, i)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n


def swift_package_file(name: str, text: str) -> tuple[list[str], list[str]]:
    """Require remote SwiftPM dependencies in Package.swift to be pinned by exact tag or 40-char commit SHA."""
    names: list[str] = []
    problems: list[str] = []
    cleaned = _strip_swift_comments(text)
    for match in SWIFT_PACKAGE_CALL.finditer(cleaned):
        open_idx = match.end() - 1
        close_idx = _scan_swift_paren(cleaned, open_idx)
        inner = cleaned[open_idx + 1 : close_idx]
        if not SWIFT_REMOTE_KEY.search(inner):
            continue
        url_m = SWIFT_URL_ARG.search(inner)
        id_m = SWIFT_ID_ARG.search(inner)
        if url_m:
            pkg = _normalize_repo_url(url_m.group(1))
        elif id_m:
            pkg = id_m.group(1).strip()
        else:
            problems.append(f"{name}: Swift package dependency has non-literal `url:` or `id:`")
            continue
        names.append(pkg)
        exact_m = SWIFT_EXACT_ARG.search(inner)
        rev_m = SWIFT_REV_ARG.search(inner)
        has_exact = exact_m is not None and TAG.match(exact_m.group(1)) is not None
        has_rev = rev_m is not None and SHA40.match(rev_m.group(1)) is not None
        if SWIFT_FLOATING_ARG.search(inner) or not (has_exact or has_rev):
            problems.append(f"{name}: Swift package `{pkg}` must be pinned with `exact:` or a 40-char `revision:`")
    return names, problems


def _check_xcodegen_package(name: str, pkg_key: object, spec: object) -> tuple[str | None, str | None]:
    if not isinstance(spec, dict):
        return None, f"{name}: package `{pkg_key}` must be a YAML mapping"
    has_remote = "url" in spec or "github" in spec
    if not has_remote:
        path = spec.get("path")
        if isinstance(path, str) and path.strip():
            return None, None
        return None, f"{name}: package `{pkg_key}` must specify `path`, `url`, or `github`"
    raw_github = spec.get("github")
    raw_url = spec.get("url")
    if isinstance(raw_github, str) and raw_github.strip():
        pkg = raw_github.strip().removesuffix(".git")
    elif isinstance(raw_url, str) and raw_url.strip():
        pkg = _normalize_repo_url(raw_url)
    else:
        return None, f"{name}: remote package `{pkg_key}` has an invalid `url` or `github` value"
    floating = XCODEGEN_FLOATING_KEYS.intersection(spec)
    exact = spec.get("exactVersion")
    rev = spec.get("revision")
    has_exact = isinstance(exact, str) and TAG.match(exact) is not None
    has_rev = isinstance(rev, str) and SHA40.match(rev) is not None
    if floating or not (has_exact or has_rev):
        return pkg, f"{name}: remote package `{pkg}` must be pinned with `exactVersion` or a 40-char `revision`"
    return pkg, None


def xcodegen_project_file(name: str, text: str) -> tuple[list[str], list[str]]:
    """Require remote packages in XcodeGen project.yml to be pinned by exactVersion or 40-char revision."""
    if yaml is None:
        return [], [f"{name}: PyYAML is required to parse XcodeGen YAML; install PyYAML"]
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [], [f"{name}: could not parse XcodeGen YAML: {exc}"]
    if doc is None:
        return [], []
    if not isinstance(doc, dict):
        return [], [f"{name}: expected top-level YAML mapping"]
    packages = doc.get("packages")
    if packages is None:
        return [], []
    if not isinstance(packages, dict):
        return [], [f"{name}: `packages` must be a mapping"]
    names: list[str] = []
    problems: list[str] = []
    for pkg_key, spec in packages.items():
        pkg, prob = _check_xcodegen_package(name, pkg_key, spec)
        if pkg:
            names.append(pkg)
        if prob:
            problems.append(prob)
    return names, problems
