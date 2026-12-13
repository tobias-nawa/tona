# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Gradle dependency parsers for tools/gates/dependencies.py (version catalog, build scripts, wrapper properties)."""

import re
import tomllib

SHA256 = re.compile(r"^[0-9a-f]{64}$")
TAG = re.compile(r"^v?\d+(\.\d+)+([-.][0-9A-Za-z]+)*$")
GRADLE_DEP_CALL = re.compile(
    r"\b(?:[A-Za-z0-9_]*(?:[Ii]mplementation|[Aa]pi|[Cc]ompileOnly|[Rr]untimeOnly|"
    r"[Aa]nnotationProcessor)|ksp|kapt|classpath|coreLibraryDesugaring|"
    r"detektPlugins|lintChecks|lintPublish|testFixtures|platform|enforcedPlatform)\s*\("
    r"(?:\s*(?:platform|enforcedPlatform|testFixtures)\s*\()?"
    r'\s*(?:"{3}|")([^"\n]+)(?:"{3}|")'
)
GRADLE_ADD_DEP = re.compile(r'\badd\s*\(\s*"[^"\n]+"\s*,\s*(?:"{3}|")([^"\n]+)(?:"{3}|")')
GRADLE_NAMED_DEP = re.compile(
    r"\b(?:[A-Za-z0-9_]*(?:[Ii]mplementation|[Aa]pi|[Cc]ompileOnly|[Rr]untimeOnly|"
    r"[Aa]nnotationProcessor)|ksp|kapt|classpath|coreLibraryDesugaring|"
    r"detektPlugins|lintChecks|lintPublish)\s*\(\s*group\s*="
)
GRADLE_PLUGIN_ID = re.compile(
    r'\bid\s*\(\s*"([^"\n]+)"\s*\)(?:\s+version\s+"([^"\n]+)"|\s*\.\s*version\s*\(\s*"([^"\n]+)"\s*\))?'
)


def _gradle_version_problem(
    name: str, alias: str, version: object, versions: dict[str, object], bom_ok: bool
) -> str | None:
    if isinstance(version, dict):
        ref = str(version.get("ref", ""))
        if not ref or ref not in versions:
            return f"{name}: `{alias}` references unknown version `{ref}`"
        return None
    if isinstance(version, str):
        return None if TAG.match(version) else f"{name}: `{alias}` version `{version}` is not a release number"
    return None if bom_ok else f"{name}: `{alias}` has no pinned version"


def _gradle_library(
    name: str, alias: str, spec: object, versions: dict[str, object], bom_groups: set[str]
) -> tuple[str | None, str | None]:
    if isinstance(spec, str):
        parts = spec.split(":")
        if len(parts) != 3 or not parts[0] or not parts[1]:
            return None, f"{name}: `{alias}` is not `group:name:version`"
        prob = None if TAG.match(parts[2]) else f"{name}: `{alias}` version `{parts[2]}` is not a release number"
        return f"{parts[0]}:{parts[1]}", prob
    if not isinstance(spec, dict):
        return None, f"{name}: `{alias}` has unsupported library entry"
    module = spec.get("module")
    if isinstance(module, str) and ":" in module:
        group, _, artifact = module.partition(":")
    else:
        group, artifact = str(spec.get("group", "")), str(spec.get("name", ""))
    if not group or not artifact:
        return None, f"{name}: `{alias}` needs `group` and `name` (or `module`)"
    is_bom = alias.endswith("-bom") or artifact.endswith("-bom")
    bom_ok = (not is_bom) and any(group == bg or group.startswith(bg + ".") for bg in bom_groups)
    return f"{group}:{artifact}", _gradle_version_problem(name, alias, spec.get("version"), versions, bom_ok)


def _gradle_bom_version_pinned(version: object, versions: dict[str, object]) -> bool:
    if isinstance(version, str):
        return TAG.match(version) is not None
    if isinstance(version, dict):
        ref = version.get("ref")
        val = versions.get(ref) if isinstance(ref, str) else None
        return isinstance(val, str) and TAG.match(val) is not None
    return False


def _gradle_bom_groups(libraries: dict[str, object], versions: dict[str, object]) -> set[str]:
    groups: set[str] = set()
    for alias, spec in libraries.items():
        if isinstance(spec, str):
            parts = spec.split(":")
            if (
                len(parts) == 3
                and parts[0]
                and (alias.endswith("-bom") or parts[1].endswith("-bom"))
                and TAG.match(parts[2])
            ):
                groups.add(parts[0])
            continue
        if not isinstance(spec, dict):
            continue
        module = spec.get("module")
        if isinstance(module, str) and ":" in module:
            group, _, artifact = module.partition(":")
        else:
            group, artifact = str(spec.get("group", "")), str(spec.get("name", ""))
        if (
            group
            and (alias.endswith("-bom") or artifact.endswith("-bom"))
            and _gradle_bom_version_pinned(spec.get("version"), versions)
        ):
            groups.add(group)
    return groups


def _gradle_plugin(name: str, alias: str, spec: object, versions: dict[str, object]) -> tuple[str | None, str | None]:
    if isinstance(spec, dict):
        pid = spec.get("id")
        if not isinstance(pid, str) or not pid:
            return None, f"{name}: `{alias}` needs `id`"
        return pid, _gradle_version_problem(name, alias, spec.get("version"), versions, False)
    if isinstance(spec, str) and ":" in spec:
        pid, _, ver = spec.partition(":")
        if not pid:
            return None, f"{name}: `{alias}` is not `id:version`"
        prob = None if TAG.match(ver) else f"{name}: `{alias}` version `{ver}` is not a release number"
        return pid, prob
    return None, f"{name}: `{alias}` has unsupported plugin entry"


def gradle_wrapper_file(name: str, text: str) -> tuple[list[str], list[str]]:
    props: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            continue
        key, sep, val = line.partition("=")
        if sep:
            props[key.strip()] = val.strip()
    problems = []
    url = props.get("distributionUrl", "")
    if not url or "gradle-" not in url:
        problems.append(f"{name}: `distributionUrl` is missing or not a versioned Gradle distribution")
    if not SHA256.match(props.get("distributionSha256Sum", "")):
        problems.append(f"{name}: `distributionSha256Sum` is missing or not 64 hex digits")
    return ["gradle"], problems


def gradle_catalog_file(name: str, text: str) -> tuple[list[str], list[str]]:
    data = tomllib.loads(text)
    versions = data.get("versions", {})
    names, problems = [], []
    for key, val in versions.items():
        if not isinstance(val, str) or not TAG.match(val):
            problems.append(f"{name}: [versions] `{key}` = `{val}` is not a release number")
    libraries = data.get("libraries", {})
    bom_groups = _gradle_bom_groups(libraries, versions)
    for alias, spec in libraries.items():
        coord, prob = _gradle_library(name, alias, spec, versions, bom_groups)
        if coord:
            names.append(coord)
        if prob:
            problems.append(prob)
    for alias, spec in data.get("plugins", {}).items():
        pid, prob = _gradle_plugin(name, alias, spec, versions)
        if pid:
            names.append(pid)
        if prob:
            problems.append(prob)
    return names, problems


def _scan_kotlin_string(text: str, start: int) -> int:
    """Return index just after a Kotlin string literal (`\"...\"` or `\"\"\"...\"\"\"`) starting at `start`."""
    n = len(text)
    if text.startswith('"""', start):
        end = text.find('"""', start + 3)
        return n if end == -1 else end + 3
    i = start + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i + 1
        i += 1
    return n


def _skip_kotlin_block_comment(text: str, start: int) -> int:
    """Skip a Kotlin nested block comment `/* ... */` starting at `start`."""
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


def _strip_kotlin_comments(text: str) -> str:
    """Strip Kotlin `//` and nested `/* ... */` comments outside string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            end = _scan_kotlin_string(text, i)
            out.append(text[i:end])
            i = end
        elif text.startswith("//", i):
            nl = text.find("\n", i)
            if nl == -1:
                break
            i = nl
        elif text.startswith("/*", i):
            out.append(" ")
            i = _skip_kotlin_block_comment(text, i)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def gradle_groovy_file(name: str, _text: str) -> tuple[list[str], list[str]]:
    """Reject Groovy .gradle scripts under mobile/android/; the Android build uses Kotlin DSL (.gradle.kts) only."""
    return [], [f"{name}: Groovy Gradle script is not allowed; use Kotlin DSL (.gradle.kts) and libs.versions.toml"]


def gradle_build_file(name: str, text: str) -> tuple[list[str], list[str]]:
    """Reject hardcoded Maven coordinates and external plugins in Gradle Kotlin scripts outside libs.versions.toml."""
    problems: list[str] = []
    cleaned = _strip_kotlin_comments(text)
    for match in GRADLE_DEP_CALL.finditer(cleaned):
        coord = match.group(1)
        problems.append(f"{name}: hardcoded dependency `{coord}` must be declared in libs.versions.toml")
    for match in GRADLE_ADD_DEP.finditer(cleaned):
        coord = match.group(1)
        if ":" in coord and not coord.startswith(":"):
            problems.append(f"{name}: hardcoded dependency `{coord}` must be declared in libs.versions.toml")
    for match in GRADLE_NAMED_DEP.finditer(cleaned):
        problems.append(
            f"{name}: hardcoded dependency `{match.group(0).strip()}...` must be declared in libs.versions.toml"
        )
    for match in GRADLE_PLUGIN_ID.finditer(cleaned):
        pid = match.group(1)
        ver = match.group(2) or match.group(3)
        if ver or "." in pid:
            problems.append(f"{name}: hardcoded plugin `{pid}` must be declared in libs.versions.toml")
    return [], problems
