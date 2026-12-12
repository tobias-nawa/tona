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
from dependencies_gradle import SHA256, TAG, gradle_catalog_file, gradle_wrapper_file

LICENSES = "docs/contribute/licenses.md"
SHA40 = re.compile(r"^[0-9a-f]{40}$")
REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*([=<>!~]=?[^\s\\;]*)?")
PRE_COMMIT_REPO = re.compile(r"^\s*-\s+repo:\s*(\S+)")
PRE_COMMIT_REV = re.compile(r"^\s*rev:\s*(\S+)")
PRE_COMMIT_DEPS = re.compile(r"additional_dependencies:\s*\[(.*)$")
PRE_COMMIT_DEPS_BLOCK = re.compile(r"^(\s*)additional_dependencies:\s*(?:#.*)?$")
PRE_COMMIT_SEQ_ITEM = re.compile(r"^(\s*)-\s+(.+?)\s*(?:#.*)?$")
UNSAFE_PIP_OPTION = re.compile(
    r"^(?:-(?:e|r|c|i|f)(?!-)"
    r"|--(?:editable|requirement|constraint|index-url|extra-index-url|find-links|trusted-host|pre)(?:=|\s|$))"
)
PIP_HASH = re.compile(r"(?:^|\s)--hash=sha256:[0-9a-f]{64}(?=\s|$)")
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
    joined = re.sub(r"\\\r?\n", " ", text)
    names, problems = [], []
    for line in joined.splitlines():
        code = line.split("#", 1)[0].strip()
        if not code:
            continue
        if code.startswith("-"):
            if bad := _unsafe_pip_option(name, code):
                problems.append(bad)
            continue
        match = REQUIREMENT.match(code)
        if not match:
            problems.append(f"{name}: unpinned or unsupported requirement `{code}`")
            continue
        package, spec = match.group(1), match.group(2) or ""
        names.append(package)
        if not spec.startswith("=="):
            problems.append(f"{name}: `{package}` is not pinned with `==`")
        if not PIP_HASH.search(code):
            problems.append(f"{name}: `{package}` has no `--hash=sha256:` (64 hex digits)")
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
        project, body = match.group(1), re.sub(r"#[^\n]*", "", match.group(2))
        names.append(project)
        tags = re.findall(r"\bGIT_TAG\s+(\S+)", body)
        has_hash = re.search(r"\bURL_HASH\s+SHA256=[0-9a-fA-F]{64}\b", body)
        if not (tags and all(SHA40.match(t) for t in tags)) and not has_hash:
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


GO_MOD_PATH = re.compile(r"^[a-z0-9][\w.\-]*\.[a-z]{2,}/\S+$")
GO_BLOCK_START = re.compile(r"^(require|replace|exclude|retract|tool)\s*\($")


def _parse_go_require(body: str) -> tuple[str, str] | None:
    parts = [p.strip('"') for p in body.split()]
    if len(parts) >= 2 and GO_MOD_PATH.match(parts[0]) and parts[1].startswith("v"):
        return parts[0], parts[1]
    return None


def _parse_go_replace(name: str, body: str, sums: str) -> tuple[str | None, tuple[str, str | None] | None, str | None]:
    lhs, sep, rhs = body.partition("=>")
    if not sep:
        return None, None, f"{name}: malformed replace directive `{body}`"
    old_parts = [p.strip('"') for p in lhs.strip().split()]
    new_parts = [p.strip('"') for p in rhs.strip().split()]
    if not old_parts or len(new_parts) != 2:
        return None, None, f"{name}: unpinned or local path replace directive `{body}`"
    target_mod, target_ver = new_parts[0], new_parts[1]
    if target_mod.startswith((".", "/")) or not GO_MOD_PATH.match(target_mod) or not target_ver.startswith("v"):
        return None, None, f"{name}: unpinned or local path replace directive `{body}`"
    old_ver = old_parts[1] if len(old_parts) >= 2 else None
    prob = (
        None
        if f"{target_mod} {target_ver} h1:" in sums
        else f"{name}: replacement `{target_mod} {target_ver}` has no hash in go.sum"
    )
    return target_mod, (old_parts[0], old_ver), prob


def _check_go_mod(
    name: str, requires: list[tuple[str, str]], replaces: list[str], sums: str
) -> tuple[list[str], list[str]]:
    names, problems = [], []
    replaced: set[tuple[str, str | None]] = set()
    for body in replaces:
        target_mod, old_key, prob = _parse_go_replace(name, body, sums)
        if target_mod:
            names.append(target_mod)
        if old_key:
            replaced.add(old_key)
        if prob:
            problems.append(prob)
    for module, version in requires:
        names.append(module)
        is_replaced = (module, version) in replaced or (module, None) in replaced
        if not is_replaced and f"{module} {version} h1:" not in sums:
            problems.append(f"{name}: `{module} {version}` has no hash in go.sum")
    return names, problems


def go_mod_file(name: str, text: str, root: Path) -> tuple[list[str], list[str]]:
    """Required and replaced modules of a go.mod and whether go.sum next to it pins each by hash."""
    sum_path = root / Path(name).parent / "go.sum"
    sums = sum_path.read_text(encoding="utf-8") if sum_path.is_file() else ""
    requires: list[tuple[str, str]] = []
    replaces: list[str] = []
    block: str | None = None
    for raw in text.splitlines():
        stripped = raw.split("//", 1)[0].strip()
        if not stripped:
            continue
        if block is not None:
            if stripped == ")":
                block = None
            elif block == "require" and (req := _parse_go_require(stripped)):
                requires.append(req)
            elif block == "replace":
                replaces.append(stripped)
            continue
        if match := GO_BLOCK_START.match(stripped):
            block = match.group(1)
        elif stripped.startswith("require ") and (req := _parse_go_require(stripped[8:].strip())):
            requires.append(req)
        elif stripped.startswith("replace "):
            replaces.append(stripped[8:].strip())
    return _check_go_mod(name, requires, replaces, sums)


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
