# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Dependency gate: nothing is pulled in that is not pinned and listed with its licence.

Usage: dependencies.py   (reads the repository; no arguments)

Every dependency of the build, the tests, the gates and the CI is checked at its source file:
- pip requirement files (`requirements*.txt`, `*.lock`): `name==version` and at least one `--hash=sha256:`;
- `.pre-commit-config.yaml`: `rev` is a release tag (`v1.2.3`, `1.2.3`) or a full commit SHA, never a branch; every
  `additional_dependencies` entry is `name==version` or `module@vX.Y.Z`;
- GitHub Actions: `uses:` pinned to a full 40-hex commit SHA (a Docker image to a `sha256:` digest);
- CMake `FetchContent_Declare` / `ExternalProject_Add`: `GIT_TAG` a full commit SHA, or `URL_HASH`;
- `toolchain/models.toml`: `revision` a full commit SHA, `sha256` of 64 hex digits per file, and a `license` text
  (entries that say UNPUBLISHED are refused by the downloader and skipped here);
- `toolchain/go.toml`: a Go version, a SHA-256 of 64 hex digits per archive of that version, a `license`, and every
  tool as `module@vX.Y.Z`;
- `mobile/android/gradle/libs.versions.toml`: `[versions]` exact release numbers and `[libraries]`/`[plugins]` pinned
  to `[versions]`, an exact version, or a declared BOM in the same catalog;
- `mobile/android/gradle/wrapper/gradle-wrapper.properties`: `distributionUrl` plus a 64-digit `distributionSha256Sum`;
- `go.mod` files: every required module has its `h1:` hash in the `go.sum` next to it;
- `engine/third_party/`: every top-level entry is named in its README, with its licence file.
Each name (package, hook repository, action, fetched project, vendored licence file) must also appear in
docs/contribute/licenses.md, which is where a reader looks up what ships and under which licence.

Why: a coding agent proposes package names from memory, and 19.7% of the recommended packages in a study of 576,000 code
samples did not exist (USENIX Security 2025, "slopsquatting"). A
pin by hash makes the name resolve to the bytes someone looked at; the list makes a new name visible in the diff.

What it cannot check: that the package is the one meant (a human looks it up once), the licence text in the list is
true, a download URL inside a script or a shell command (`pip install x` in a workflow `run:` is not seen), and the
transitive dependencies of an unhashed tool (only hashed requirement files are accepted, so those are covered).
"""

import re
import sys
import tomllib
from pathlib import Path

from common import repo_root, report, tracked_files

LICENSES = "docs/contribute/licenses.md"
SHA40 = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
TAG = re.compile(r"^v?\d+(\.\d+)+([-.][0-9A-Za-z]+)*$")
REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*([=<>!~]=?[^\s\\;]*)?")
PRE_COMMIT_REPO = re.compile(r"^\s*-\s+repo:\s*(\S+)")
PRE_COMMIT_REV = re.compile(r"^\s*rev:\s*(\S+)")
PRE_COMMIT_DEPS = re.compile(r"additional_dependencies:\s*\[(.*)$")
PRE_COMMIT_DEPS_BLOCK = re.compile(r"^(\s*)additional_dependencies:\s*(?:#.*)?$")
PRE_COMMIT_SEQ_ITEM = re.compile(r"^(\s*)-\s+(.+?)\s*(?:#.*)?$")
UNSAFE_PIP_OPTION = re.compile(
    r"^(?:-(?:e|r|c|i|f)(?!-)|--(?:editable|requirement|constraint|index-url|extra-index-url|find-links)(?:=|\s|$))"
)
# AMD ROCm wheels are not on PyPI; every package in this lockfile is still SHA-256 pinned.
ALLOWED_PIP_INDEX_URLS = {"toolchain/rocm-10.1.lock": "https://stable.repo.amd.com/rocm/whl-next/"}
USES = re.compile(r"^\s*(?:-\s+)?uses:\s*([^\s#]+)")
CONTAINER_IMAGE = re.compile(r"^\s*(?:container|image):\s*[\"']?([^\s#\"']+)[\"']?")
FROM_IMAGE = re.compile(r"^\s*FROM(?:\s+--\S+)*\s+(\S+)", re.IGNORECASE)


def normal(name: str) -> str:
    return re.sub(r"[_.]+", "-", name.strip().lower())


def listed(key: str, licences: str) -> bool:
    """Whether the key stands in the licence list as a word (a name may not hide in a longer one)."""
    pattern = r"(?<![a-z0-9-])" + re.escape(normal(key)) + r"(?![a-z0-9])"
    return re.search(pattern, normal(licences)) is not None


def _unsafe_pip_option(name: str, stripped: str) -> str | None:
    if not UNSAFE_PIP_OPTION.match(stripped):
        return None
    if stripped.startswith(("--index-url", "-i")):
        parts = re.split(r"[\s=]+", stripped, maxsplit=1)
        if len(parts) == 2 and ALLOWED_PIP_INDEX_URLS.get(name) == parts[1].strip():
            return None
    return f"{name}: unsafe or unpinned pip option `{stripped}`"


def pip_file(name: str, text: str) -> tuple[list[str], list[str]]:
    """(names, problems) of one requirement file. Logical lines continue on a trailing backslash."""
    joined = re.sub(r"\\\n", " ", text)
    names, problems = [], []
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-"):
            if bad := _unsafe_pip_option(name, stripped):
                problems.append(bad)
            continue
        match = REQUIREMENT.match(stripped)
        if not match:
            continue
        package, spec = match.group(1), match.group(2) or ""
        names.append(package)
        if not spec.startswith("=="):
            problems.append(f"{name}: `{package}` is not pinned with `==`")
        if "--hash=sha256:" not in stripped:
            problems.append(f"{name}: `{package}` has no `--hash=sha256:`")
    return names, problems


PRE_COMMIT_PIP_PIN = re.compile(r"==\d+(?:\.\d+)*(?:[A-Za-z][0-9A-Za-z]*)?(?:[._+-][0-9A-Za-z]+)*$")
PRE_COMMIT_GO_PIN = re.compile(r"@v?\d+(?:\.\d+)+(?:[-.+][0-9A-Za-z]+)*$")


def _record_pre_commit_dep(name: str, repo: str, dep: str, names: list[str], problems: list[str]) -> None:
    package = re.split(r"==|@", dep)[0]
    names.append(package)
    if not (PRE_COMMIT_PIP_PIN.search(dep) or PRE_COMMIT_GO_PIN.search(dep)):
        problems.append(f"{name}: additional dependency `{dep}` of {repo} is not pinned (`==` or `@vX.Y.Z`)")


def _collect_flow_deps(first: str, lines) -> str:
    clean = re.sub(r"(?:^|\s)#.*$", "", first)
    if "]" in clean:
        return clean.partition("]")[0]
    parts = [clean]
    for line in lines:
        clean = re.sub(r"(?:^|\s)#.*$", "", line)
        if "]" in clean:
            parts.append(clean.partition("]")[0])
            break
        parts.append(clean)
    return " ".join(parts)


def _record_flow_deps(name: str, repo: str, content: str, names: list[str], problems: list[str]) -> None:
    for raw in re.findall(r"[^\s,\"'][^,\"']*", content):
        if dep := raw.strip():
            _record_pre_commit_dep(name, repo, dep, names, problems)


def pre_commit_file(name: str, text: str) -> tuple[list[str], list[str]]:
    names, problems, repo = [], [], ""
    deps_indent: int | None = None
    lines = iter(text.splitlines())
    for line in lines:
        if deps_indent is not None:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            item = PRE_COMMIT_SEQ_ITEM.match(line)
            if item and len(item.group(1)) >= deps_indent:
                _record_pre_commit_dep(name, repo, item.group(2).strip().strip("\"'"), names, problems)
                continue
            deps_indent = None
        if match := PRE_COMMIT_REPO.match(line):
            repo = match.group(1)
            if repo != "local":
                names.append(re.sub(r"^https?://[^/]+/", "", repo).removesuffix(".git"))
            continue
        if (match := PRE_COMMIT_REV.match(line)) and not (TAG.match(match.group(1)) or SHA40.match(match.group(1))):
            problems.append(f"{name}: `rev: {match.group(1)}` of {repo} is neither a release tag nor a full commit SHA")
        if match := PRE_COMMIT_DEPS.search(line):
            _record_flow_deps(name, repo, _collect_flow_deps(match.group(1), lines), names, problems)
            continue
        if block := PRE_COMMIT_DEPS_BLOCK.match(line):
            deps_indent = len(block.group(1))
    return names, problems


def workflow_file(name: str, text: str) -> tuple[list[str], list[str]]:
    names, problems = [], []
    for number, line in enumerate(text.splitlines(), start=1):
        img = CONTAINER_IMAGE.match(line)
        if img:
            image = img.group(1)
            if not image.startswith("${{") and "@sha256:" not in image:
                problems.append(f"{name}:{number}: container image `{image}` is not pinned to a `@sha256:` digest")
            continue
        match = USES.match(line)
        if not match or match.group(1).startswith("./"):
            continue
        ref = match.group(1)
        action, _, pinned = ref.partition("@")
        if action.startswith("docker://"):
            if "@sha256:" not in ref:
                problems.append(f"{name}:{number}: `{ref}` is not pinned to a digest")
            continue
        names.append("/".join(action.split("/")[:2]))
        if not SHA40.match(pinned):
            problems.append(f"{name}:{number}: `{ref}` is not pinned to a full commit SHA")
    return names, problems


def containerfile(name: str, text: str) -> tuple[list[str], list[str]]:
    problems = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = FROM_IMAGE.match(line)
        if not match:
            continue
        image = match.group(1)
        if image.lower() != "scratch" and "@sha256:" not in image:
            problems.append(f"{name}:{number}: base image `{image}` is not pinned to a `@sha256:` digest")
    return [], problems


def pdfium_file(name: str, text: str) -> tuple[list[str], list[str]]:
    data = tomllib.loads(text).get("pdfium", {})
    problems = []
    if not SHA40.match(str(data.get("commit", ""))):
        problems.append(f"{name}: [pdfium] `commit` is not a full commit SHA")
    if not str(data.get("license", "")).strip():
        problems.append(f"{name}: [pdfium] has no `license`")
    sums = data.get("sha256", {})
    if not sums:
        problems.append(f"{name}: [pdfium.sha256] lists no archive")
    for archive, digest in sums.items():
        if not SHA256.match(str(digest)):
            problems.append(f"{name}: `{archive}` has no 64-digit sha256")
    return ["PDFium"], problems


def browser_lock_file(name: str, text: str) -> tuple[list[str], list[str]]:
    data = tomllib.loads(text)
    problems = []
    if not TAG.match(str(data.get("version", ""))):
        problems.append(f"{name}: `version` is not a release number")
    if not SHA256.match(str(data.get("sha256", ""))):
        problems.append(f"{name}: `sha256` is not 64 hex digits")
    if not isinstance(data.get("size"), int) or data["size"] <= 0:
        problems.append(f"{name}: `size` must be a positive integer")
    return ["Chrome for Testing"], problems


def cmake_file(name: str, text: str) -> tuple[list[str], list[str]]:
    names, problems = [], []
    for match in re.finditer(
        r"(?:FetchContent_Declare|ExternalProject_Add)\s*\(\s*(\S+)([^)]*)\)", text, re.IGNORECASE
    ):
        project, body = match.group(1), match.group(2)
        names.append(project)
        tag = re.search(r"GIT_TAG\s+(\S+)", body)
        has_hash = re.search(r"URL_HASH\s+SHA256=[0-9a-fA-F]{64}", body)
        if not (tag and SHA40.match(tag.group(1))) and not has_hash:
            problems.append(f"{name}: `{project}` needs `GIT_TAG <full commit SHA>` or `URL_HASH SHA256=...`")
    return names, problems


def models_file(name: str, text: str) -> tuple[list[str], list[str]]:
    problems = []
    for key, entry in tomllib.loads(text).items():
        if not isinstance(entry, dict) or entry.get("revision") == "UNPUBLISHED":
            continue
        if not SHA40.match(str(entry.get("revision", ""))):
            problems.append(f"{name}: [{key}] `revision` is not a full commit SHA")
        if not str(entry.get("license", "")).strip():
            problems.append(f"{name}: [{key}] has no `license`")
        for item in entry.get("files", []):
            if not SHA256.match(str(item.get("sha256", ""))):
                problems.append(f"{name}: [{key}] `{item.get('path', '?')}` has no 64-digit `sha256`")
            if "revision" in item and not SHA40.match(str(item["revision"])):
                problems.append(f"{name}: [{key}] `{item.get('path', '?')}` revision is not a full commit SHA")
    return [], problems


def go_toolchain_file(name: str, text: str) -> tuple[list[str], list[str]]:
    data = tomllib.loads(text)
    go = data.get("go", {})
    version = str(go.get("version", ""))
    problems = []
    if not TAG.match(version):
        problems.append(f"{name}: [go] `version` is not a release number")
    if not str(go.get("license", "")).strip():
        problems.append(f"{name}: [go] has no `license`")
    sums = go.get("sha256", {})
    if not sums:
        problems.append(f"{name}: [go.sha256] lists no archive")
    for archive, digest in sums.items():
        if not archive.startswith(f"go{version}.") or not SHA256.match(str(digest)):
            problems.append(f"{name}: `{archive}` is not an archive of go{version} with a 64-digit sha256")
    names = ["go"]
    for tool, ref in data.get("tools", {}).items():
        module, _, pinned = str(ref).partition("@")
        names.append(module)
        if not TAG.match(pinned):
            problems.append(f"{name}: tool `{tool}` is not pinned to a release (`module@vX.Y.Z`)")
    return names, problems


GO_REQUIRE = re.compile(r"^\s*(?:require\s+)?([a-z0-9][\w.\-]*\.[a-z]{2,}/\S+)\s+(v\S+)", re.MULTILINE)


def go_mod_file(name: str, text: str, root: Path) -> tuple[list[str], list[str]]:
    """Required modules of a go.mod and whether go.sum next to it pins each by hash."""
    sum_path = root / Path(name).parent / "go.sum"
    sums = sum_path.read_text(encoding="utf-8") if sum_path.is_file() else ""
    names, problems = [], []
    for module, version in GO_REQUIRE.findall(text):
        names.append(module)
        if f"{module} {version} h1:" not in sums:
            problems.append(f"{name}: `{module} {version}` has no hash in go.sum")
    return names, problems


def vendored(root: Path) -> tuple[list[str], list[str]]:
    base = root / "engine/third_party"
    if not base.is_dir():
        return [], []
    readme = (base / "README.md").read_text(encoding="utf-8") if (base / "README.md").is_file() else ""
    names, problems = [], []
    for entry in sorted(base.iterdir()):
        if entry.name == "README.md":
            continue
        if entry.name.startswith("LICENSE-"):
            names.append(entry.name)
        if (
            entry.name not in readme
            and f"{entry.name}/" not in readme
            and entry.name.removeprefix("LICENSE-") not in readme
        ):
            problems.append(f"engine/third_party/{entry.name} is not named in engine/third_party/README.md")
    return names, problems


def is_requirement_file(path: str) -> bool:
    base = Path(path).name
    return ("requirements" in base and base.endswith(".txt")) or base.endswith(".lock")


def is_containerfile(path: str) -> bool:
    base = Path(path).name
    return base == "Containerfile" or base.startswith("Containerfile.")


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
    bom_ok = any(group == bg or group.startswith(bg + ".") for bg in bom_groups)
    return f"{group}:{artifact}", _gradle_version_problem(name, alias, spec.get("version"), versions, bom_ok)


def _gradle_bom_groups(libraries: dict[str, object]) -> set[str]:
    groups: set[str] = set()
    for alias, spec in libraries.items():
        if isinstance(spec, str):
            parts = spec.split(":")
            if len(parts) == 3 and parts[0] and (alias.endswith("-bom") or parts[1].endswith("-bom")):
                groups.add(parts[0])
            continue
        if not isinstance(spec, dict):
            continue
        module = spec.get("module")
        if isinstance(module, str) and ":" in module:
            group, _, artifact = module.partition(":")
        else:
            group, artifact = str(spec.get("group", "")), str(spec.get("name", ""))
        if group and (alias.endswith("-bom") or artifact.endswith("-bom")):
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
    bom_groups = _gradle_bom_groups(libraries)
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


def handler(path: str):
    """The parser for a tracked file, or None when it is no dependency source."""
    if is_requirement_file(path):
        return pip_file
    if path == ".pre-commit-config.yaml":
        return pre_commit_file
    if path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml")):
        return workflow_file
    if path.endswith(("CMakeLists.txt", ".cmake")):
        return cmake_file
    if path in ("toolchain/models.toml", "tools/coder_requant/sources.toml"):
        return models_file
    if path == "toolchain/go.toml":
        return go_toolchain_file
    if path == "toolchain/pdfium.toml":
        return pdfium_file
    if path == "app/uitest/browser.lock.toml":
        return browser_lock_file
    if path == "mobile/android/gradle/libs.versions.toml":
        return gradle_catalog_file
    if path == "mobile/android/gradle/wrapper/gradle-wrapper.properties":
        return gradle_wrapper_file
    if is_containerfile(path):
        return containerfile
    return None


def collect(root: Path) -> tuple[list[str], list[str]]:
    names: list[str] = []
    problems: list[str] = []
    files = set(tracked_files((".txt", ".lock", ".yml", ".yaml", ".cmake", ".toml", ".properties", "go.mod")))
    files.update(f for f in tracked_files(("",)) if is_containerfile(f))
    for path in sorted(files):
        text = (root / path).read_text(encoding="utf-8", errors="replace")
        if path.endswith("go.mod"):
            found, bad = go_mod_file(path, text, root)
        elif parse := handler(path):
            found, bad = parse(path, text)
        else:
            continue
        names += found
        problems += bad
    found, bad = vendored(root)
    return names + found, problems + bad


def main() -> int:
    root = repo_root()
    names, problems = collect(root)
    licences = (root / LICENSES).read_text(encoding="utf-8")
    for key in sorted(set(names), key=str.lower):
        if not listed(key, licences):
            problems.append(f"`{key}` is not listed in {LICENSES} (name, where it is used, licence)")
    return report("dependencies", sorted(problems), len(set(names)), "See the header of tools/gates/dependencies.py.")


if __name__ == "__main__":
    sys.exit(main())
