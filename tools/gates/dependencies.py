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
- CMake test targets: `tona_unit_test` and `add_executable` are not placed inside an `if(EXISTS <file>)` (CI has no
  model files, so such a target is never compiled or linted); the exception is a file the block links. Build the target
  always and let the test skip with `SKIP_RETURN_CODE 77`;
- `toolchain/models.toml`: `revision` a full commit SHA, `sha256` of 64 hex digits per file, and a `license` text
  (entries that say UNPUBLISHED are refused by the downloader and skipped here);
- `toolchain/go.toml`: a Go version, a SHA-256 of 64 hex digits per archive of that version, a `license`, and every
  tool as `module@vX.Y.Z`;
- `mobile/android/gradle/*.versions.toml`: `[versions]` exact release numbers and `[libraries]`/`[plugins]` pinned
  to `[versions]`, an exact version, or a declared BOM in the same catalog;
- `mobile/android/**/*.gradle.kts`: no hardcoded Maven coordinates or plugin `id(...)` outside `libs.versions.toml`
  (Groovy `*.gradle` scripts are rejected);
- `mobile/android/gradle/wrapper/gradle-wrapper.properties`: `distributionUrl` plus a 64-digit `distributionSha256Sum`;
- `mobile/ios/Package*.swift` and `mobile/ios/project.y{,a}ml`: remote packages pinned by exact version or 40-char SHA;
- `go.mod` files: every required module has its `h1:` hash in the `go.sum` next to it (`go.work` and `go.work.sum` are
  rejected);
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
from dependencies_cmake import _strip_cmake_comments as _strip_cmake_comments
from dependencies_cmake import cmake_file
from dependencies_go import go_mod_file, go_work_file
from dependencies_gradle import (
    SHA256,
    TAG,
    gradle_build_file,
    gradle_catalog_file,
    gradle_groovy_file,
    gradle_wrapper_file,
)
from dependencies_ios import swift_package_file, xcodegen_project_file
from dependencies_pip import ALLOWED_PIP_INDEX_URLS as ALLOWED_PIP_INDEX_URLS
from dependencies_pip import pip_file

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

LICENSES = "docs/contribute/licenses.md"
SHA40 = re.compile(r"^[0-9a-f]{40}$")
PRE_COMMIT_REPO = re.compile(r"^\s*-\s+repo:\s*(\S+)")
PRE_COMMIT_REV = re.compile(r"^\s*rev:\s*(\S+)")
PRE_COMMIT_DEPS = re.compile(r"additional_dependencies:\s*\[(.*)$")
PRE_COMMIT_DEPS_BLOCK = re.compile(r"^(\s*)additional_dependencies:\s*(?:#.*)?$")
PRE_COMMIT_SEQ_ITEM = re.compile(r"^(\s*)-\s+(.+?)\s*(?:#.*)?$")
FROM_IMAGE = re.compile(r"^\s*FROM(?:\s+--\S+)*\s+(\S+)", re.IGNORECASE)


def normal(name: str) -> str:
    return re.sub(r"[_.]+", "-", name.strip().lower())


def listed(key: str, licences: str) -> bool:
    """Whether the key stands in the licence list as a word (a name may not hide in a longer one)."""
    pattern = r"(?<![a-z0-9-])" + re.escape(normal(key)) + r"(?![a-z0-9])"
    return re.search(pattern, normal(licences)) is not None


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


def _check_workflow_image(name: str, image: str, problems: list[str]) -> None:
    if image and not image.startswith("${{") and "@sha256:" not in image:
        problems.append(f"{name}: container image `{image}` is not pinned to a `@sha256:` digest")


def _check_workflow_container(name: str, container: object, problems: list[str]) -> None:
    if isinstance(container, str):
        _check_workflow_image(name, container.strip(), problems)
    elif isinstance(container, dict) and isinstance(container.get("image"), str):
        _check_workflow_image(name, container["image"].strip(), problems)


def _check_workflow_uses(name: str, ref: str, names: list[str], problems: list[str]) -> None:
    if not ref or ref.startswith("./"):
        return
    action, _, pinned = ref.partition("@")
    if action.startswith("docker://"):
        if "@sha256:" not in ref:
            problems.append(f"{name}: `{ref}` is not pinned to a digest")
        return
    names.append("/".join(action.split("/")[:2]))
    if not SHA40.match(pinned):
        problems.append(f"{name}: `{ref}` is not pinned to a full commit SHA")


def _check_workflow_steps(name: str, steps: list[object], names: list[str], problems: list[str]) -> None:
    for step in steps:
        if isinstance(step, dict) and isinstance(step.get("uses"), str):
            _check_workflow_uses(name, step["uses"].strip(), names, problems)


def _check_workflow_job(name: str, job: dict[object, object], names: list[str], problems: list[str]) -> None:
    if isinstance(job.get("uses"), str):
        _check_workflow_uses(name, job["uses"].strip(), names, problems)
    if "container" in job:
        _check_workflow_container(name, job["container"], problems)
    if isinstance(job.get("image"), str):
        _check_workflow_image(name, job["image"].strip(), problems)
    if isinstance(job.get("services"), dict):
        for service in job["services"].values():
            _check_workflow_container(name, service, problems)
    if isinstance(job.get("steps"), list):
        _check_workflow_steps(name, job["steps"], names, problems)


def workflow_file(name: str, text: str) -> tuple[list[str], list[str]]:
    if yaml is None:
        return [], [f"{name}: PyYAML is required to parse workflow YAML; install PyYAML"]
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [], [f"{name}: could not parse workflow YAML: {exc}"]
    names: list[str] = []
    problems: list[str] = []
    if isinstance(doc, list):
        _check_workflow_steps(name, doc, names, problems)
    elif isinstance(doc, dict):
        jobs = doc.get("jobs")
        if isinstance(jobs, dict):
            for job in jobs.values():
                if isinstance(job, dict):
                    _check_workflow_job(name, job, names, problems)
        _check_workflow_job(name, doc, names, problems)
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


ALLOWED_BROWSER_URL_PREFIXES = (
    "https://cdn.playwright.dev/builds/cft/",
    "https://storage.googleapis.com/chrome-for-testing-public/",
)


def browser_lock_file(name: str, text: str) -> tuple[list[str], list[str]]:
    data = tomllib.loads(text)
    problems = []
    if not TAG.match(str(data.get("version", ""))):
        problems.append(f"{name}: `version` is not a release number")
    url = data.get("url")
    if not isinstance(url, str) or not url.startswith(ALLOWED_BROWSER_URL_PREFIXES):
        problems.append(f"{name}: `url` must start with one of {', '.join(ALLOWED_BROWSER_URL_PREFIXES)}")
    if not SHA256.match(str(data.get("sha256", ""))):
        problems.append(f"{name}: `sha256` is not 64 hex digits")
    size = data.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        problems.append(f"{name}: `size` must be a positive integer")
    return ["Chrome for Testing"], problems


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


SWIFT_MANIFEST = re.compile(r"^mobile/ios/Package(?:@swift-[^/]+)?\.swift$")


def is_requirement_file(path: str) -> bool:
    base = Path(path).name
    return ("requirements" in base and base.endswith(".txt")) or base.endswith(".lock")


def is_containerfile(path: str) -> bool:
    base = Path(path).name
    return base == "Containerfile" or base.startswith("Containerfile.")


def is_swift_manifest(path: str) -> bool:
    return SWIFT_MANIFEST.match(path) is not None


def is_go_work_file(path: str) -> bool:
    return Path(path).name in ("go.work", "go.work.sum")


EXACT_HANDLERS = {
    ".pre-commit-config.yaml": pre_commit_file,
    "toolchain/models.toml": models_file,
    "tools/coder_requant/sources.toml": models_file,
    "toolchain/go.toml": go_toolchain_file,
    "toolchain/pdfium.toml": pdfium_file,
    "app/uitest/browser.lock.toml": browser_lock_file,
    "mobile/android/gradle/wrapper/gradle-wrapper.properties": gradle_wrapper_file,
    "mobile/ios/project.yml": xcodegen_project_file,
    "mobile/ios/project.yaml": xcodegen_project_file,
}


def _gradle_handler(path: str):
    if path.startswith("mobile/android/gradle/") and path.endswith(".versions.toml"):
        return gradle_catalog_file
    if path.startswith("mobile/android/") and path.endswith(".gradle.kts"):
        return gradle_build_file
    if path.startswith("mobile/android/") and path.endswith(".gradle"):
        return gradle_groovy_file
    return None


def handler(path: str):
    """The parser for a tracked file, or None when it is no dependency source."""
    if exact := EXACT_HANDLERS.get(path):
        return exact
    if is_go_work_file(path):
        return go_work_file
    if is_requirement_file(path):
        return pip_file
    if is_swift_manifest(path):
        return swift_package_file
    if path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml")):
        return workflow_file
    if path.endswith(("CMakeLists.txt", ".cmake")):
        return cmake_file
    if gradle := _gradle_handler(path):
        return gradle
    if is_containerfile(path):
        return containerfile
    return None


def collect(root: Path) -> tuple[list[str], list[str]]:
    names: list[str] = []
    problems: list[str] = []
    suffixes = (
        ".txt",
        ".lock",
        ".yml",
        ".yaml",
        ".cmake",
        ".toml",
        ".properties",
        ".gradle",
        ".gradle.kts",
        "Package.swift",
        "go.mod",
        "go.work",
        "go.work.sum",
    )
    files = set(tracked_files(suffixes))
    files.update(f for f in tracked_files(("",)) if is_containerfile(f) or is_swift_manifest(f))
    for path in sorted(files):
        if path.endswith("go.mod"):
            text = (root / path).read_text(encoding="utf-8", errors="replace")
            found, bad = go_mod_file(path, text, root)
        elif parse := handler(path):
            text = (root / path).read_text(encoding="utf-8", errors="replace")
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
