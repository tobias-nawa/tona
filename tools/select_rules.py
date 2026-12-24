# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Path rules of tools/select_checks.py: what the build graph cannot know. Files that steer the build or the golden
runs trigger everything, documents trigger only the gates, and every engine file gets a change class of
docs/contribute/measurement.md. An unknown case is never settled downwards: it triggers everything."""

import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

GOLDEN_BINARIES = {
    "tona-hip-gen": ["gpu", "cpu plan", "prefill", "prefill dflash"],
    "tona-gen": ["gpu", "cpu plan", "prefill", "prefill dflash"],
    "tona-cuda-bench": ["gpu", "cpu plan", "prefill", "prefill dflash"],
    "tona-server": ["server"],
}
ALL_GOLDENS = ["gpu", "cpu plan", "prefill", "prefill dflash", "server"]

# Supported hardware profiles grouped by backend family (docs/backends/, docs/hardware/).
BACKEND_PROFILES: dict[str, tuple[str, ...]] = {
    "hip": ("hip-gfx1200",),
    "cuda": ("cuda-sm89", "cuda-sm120"),
    "metal": ("metal-m1max",),
}
ALL_PROFILES: tuple[str, ...] = ("hip-gfx1200", "cuda-sm89", "cuda-sm120", "metal-m1max")
# Tier-1 release-blocking profiles backed by maintainer hardware.
TIER1_PROFILES: tuple[str, ...] = ALL_PROFILES
# Shared engine modules that affect every supported backend (AGENTS.md rule 1).
SHARED_ENGINE_PREFIXES = (
    "engine/core/",
    "engine/models/",
    "engine/cpu/",
    "engine/gguf/",
    "engine/base/",
    "engine/server/",
    "engine/context/",
    "engine/media/",
    "engine/watermark/",
)
SHARED_ENGINE_APPS = ("engine/apps/tona_server", "engine/apps/tona_gen", "engine/apps/tona_check")

# Files outside the build graph that steer the build or feed the golden runs (the former ENGINE_PATHS of
# scripts/gpu-status.sh, which now has no list of its own)
TRIGGER_FILES = {
    "scripts/golden.sh",
    "scripts/golden-server.sh",
    "scripts/bench-long-code.txt",  # prompt of the prefill variants and of the server golden
    "scripts/build-mtp-vocab.py",  # generates engine/models/qwen4exp/data/mtp_vocab.inc
    "tools/gen_tables.py",  # generates engine/gguf/quant_tables.h and unicode_tables.h
}
TRIGGER_PREFIXES = ("toolchain/",)
# tona-app is a separate program that talks to the engine over HTTP; nothing of it goes into an engine build
APP_PREFIXES = ("app/",)
# CMake files are compared by tools/select_cmake.py
APP_FILES = {"toolchain/go.toml", "scripts/go.sh", "toolchain/pdfium.toml", "scripts/pdfium.sh"}
# release/rebuilders/ holds keys of rebuilders, which only release-sign.sh reads; no build uses them
DOC_PREFIXES = ("docs/", "research/", "release/licenses/", "release/rebuilders/", ".github/")
DOC_FILES = {"LICENSE", ".gitignore"}
CONFIG_FILES = {
    ".pre-commit-config.yaml", "ruff.toml", "pyproject.toml", ".clang-format", ".clang-tidy", ".clangd", "justfile",
    "engine/layers.toml",
}  # fmt: skip
SCRIPT_PREFIXES = ("scripts/", "tools/", "bench/")
# Headers and expected tokens of the mini models: read only by tools/mini_token_check.py, never by an engine build
TEST_DATA_PREFIXES = ("data/mini-models/",)
# Model records and the offer data: embedded by tools/gen_offer_data.py into tona_offer (the installer and the client),
# checked by the offer gate; no engine binary with a golden check reads them
MODELDB_PREFIX = "data/modeldb/"
# Build-time C++ code generators for tona_offer and tona_install_core: no engine binary with a golden check links them
INSTALLER_GENERATOR_FILES = frozenset(
    {
        "tools/gen_installer_data.py",
        "tools/gen_offer_data.py",
        "tools/gen_app_icons.py",
    }
)
# Native mobile companion apps (iOS/Android) and cross-platform contract schemas/vectors: no engine binary reads them
MOBILE_PREFIX = "mobile/"
CONTRACT_PREFIX = "data/contracts/"

# Engine files off the hot path (C2): everything else in the engine counts as hot path (C3), the higher class
OFF_HOT_PATH = re.compile(
    r"engine/(update/|apps/tona_(top|chat|gguf|model|tokenize|ref|ple|sfx|spec)|backends/hip/tools/tona_(wide|expert|gemm)"
    r"|server/(api|routes_|http_util|request_options|system_status)|apps/tona_server\.|models/(?:[^/]+/)?chat/)"
)
COMPUTE_PATHS = re.compile(
    r"engine/(backends/hip/|cpu/|gguf/quant|models/(?:[^/]+/)?ref/|models/nemotron_h/dflash)"
)  # code whose numbers decide the output
# File name parts that mark long-context state and memory pressure paths; a name part, so that `mapping` is no `pin`
LONG_CONTEXT = {
    "rope", "yarn", "idx", "topk", "kv", "cache", "seq", "stash", "checkpoint", "ctx", "context", "budget", "plan",
    "attn", "dattn",
}  # fmt: skip
PRESSURE = {
    "pinned", "pin", "stall", "alloc", "upload", "budget", "guarded", "uring", "wait", "abort", "prefetch", "stash",
    "checkpoint", "omp",
}  # fmt: skip
STASH = {"stash", "cache", "checkpoint", "prompt"}
# Files that affect tona-app tool calling: prompts/schemas, chat templates/parsers, and the eval harness/baseline
APP_TOOLS_FILES = {
    "bench/agent/app_tools_eval.py",
    "bench/agent/app_tools_baseline.json",
    "bench/agent/app_tools_launch.py",
}
APP_TOOLS_CHAT_PATH = re.compile(r"^engine/models/(?:[^/]+/)?chat/")

RECIPES = {
    "C0": ["R0"],
    "C1": ["R0", "R1"],
    "C2": ["R0", "R1", "R3"],
    "C3": ["R0", "R1", "R3", "R5"],
    "C5": ["R0", "R1", "R3", "R4", "R5"],
}
RECIPE_NAMES = {
    "R0": "gates (just lint)",
    "R1": "unit tests (just test)",
    "R2": "kernel identity (scripts/isa-diff.py base build against yours)",
    "R3": "golden checks (those the build graph reaches)",
    "R4": "bit-exact (scripts/ab.py, TONA_DETERMINISTIC=1, workloads mid and long)",
    "R5": "speed (scripts/ab.py, workloads of the affected rates)",
    "R7": "long-context run (scripts/ab.py workload huge, bench/needle --hard)",
    "R8": "pressure series (20 requests, 10 under page-cache pressure, TONA_DIAG=1)",
}
CLASS_NAMES = {
    "C0": "docs, research, comments",
    "C1": "scripts, tools, bench, tests that feed no golden check",
    "C2": "host code off the hot path",
    "C3": "host code on the hot path",
    "C5": "device code or unknown: assume the machine code changes",
    "C7": "long context",
    "C8": "stability: stalls, memory pressure, recovery",
}


@dataclass
class Verdict:
    """What one changed file demands."""

    path: str
    why: str
    cls: str = "C1"
    everything: bool = False
    goldens: list[str] = field(default_factory=list)
    unit: list[str] = field(default_factory=list)  # ctest names
    unit_all: bool = False
    python: bool = False
    installer: bool = False
    compute: bool = False
    long_context: bool = False
    pressure: bool = False
    stash: bool = False
    app_tools_eval: bool = False
    via: list[str] = field(default_factory=list)  # the binaries it goes into


def parts(path: str) -> set[str]:
    return set(re.split(r"[_./-]+", path.rsplit("/", 1)[-1].lower()))


def is_app_tools_path(path: str) -> bool:
    """True when a change can alter tona-app prompts, tool schemas, or chat-template tool parsing."""
    if path in APP_TOOLS_FILES:
        return True
    if path.startswith("app/internal/agent/"):
        return path.endswith(".go") and not path.endswith("_test.go")
    if APP_TOOLS_CHAT_PATH.match(path):
        return not is_test_path(path) and not path.endswith(".md")
    return False


def everything(path: str, why: str) -> Verdict:
    return Verdict(
        path,
        why,
        cls="C5",
        everything=True,
        goldens=list(ALL_GOLDENS),
        unit_all=True,
        compute=True,
        app_tools_eval=is_app_tools_path(path),
    )


def separate_program(path: str) -> Verdict | None:
    """Non-engine programs and data (tona-app, mobile, contracts, modeldb): no engine golden reads them."""
    if path.startswith(APP_PREFIXES) or path in APP_FILES:
        return Verdict(
            path,
            "tona-app or its Go pins: no engine output, its Go tests run in just test",
            cls="C1",
            python=True,
            app_tools_eval=is_app_tools_path(path),
        )
    if path.startswith(MOBILE_PREFIX):
        return Verdict(path, "mobile companion app: no engine output, gates and mobile tests", cls="C1", python=True)
    if path.startswith(CONTRACT_PREFIX):
        why = "cross-platform contract schemas and vectors: no engine output, app and mobile contract tests"
        return Verdict(path, why, cls="C1", python=True)
    if path.startswith(MODELDB_PREFIX):
        why = "model records and offer data: the offer gate, the unit tests and the installer tests, no golden"
        return Verdict(path, why, cls="C1", unit_all=True, python=True, installer=True)
    if path in INSTALLER_GENERATOR_FILES:
        why = "installer or offer code generator: unit tests and installer tests, no golden"
        return Verdict(path, why, cls="C1", unit_all=True, python=True, installer=True)
    return None


def is_cmake_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name == "CMakeLists.txt" or name.endswith(".cmake")


def is_hip_cmake(path: str) -> bool:
    """HIP-only CMake files whose effect a Linux HIP configure in select_cmake.py can decide."""
    return path.startswith("engine/backends/hip/") and is_cmake_path(path)


def _kv_plan_sources(root: Path) -> str:
    """The files `${TONA_KV_PLAN_SOURCES}` stands for (installer/kv_plan_sources.cmake), as `/installer/core/f.cpp`"""
    text = (root / "installer" / "kv_plan_sources.cmake").read_text(errors="replace")
    names = re.search(r"foreach\(\s*f\s+([^)]*)\)", text)
    return " ".join(f"/installer/core/{f}.cpp" for f in (names.group(1).split() if names else []))


@cache
def _engine_unit_test_sources() -> dict[str, str]:
    """ctest name -> the text of its tona_unit_test(...) block in engine/**/*.cmake; a named source list is expanded."""
    root = Path(__file__).resolve().parents[1]
    found: dict[str, str] = {}
    for cmake in sorted((root / "engine").rglob("*.cmake")):
        for name, body in re.findall(r"tona_unit_test\(\s*(\w+)([^)]*)\)", cmake.read_text(errors="replace")):
            if "${TONA_KV_PLAN_SOURCES}" in body:
                body = body.replace("${TONA_KV_PLAN_SOURCES}", _kv_plan_sources(root))
            found[name] = body
    return found


def engine_tests_compiling(path: str) -> list[str]:
    """Engine unit tests that compile this installer source themselves (setup_plan_matrix builds
    installer/core/setup/kv_plan.cpp): a change there builds and runs them, not only the installer's tests."""
    return sorted(n for n, body in _engine_unit_test_sources().items() if "/" + path in body)


def outside_engine(path: str) -> Verdict | None:
    """Rules for files that are not engine sources; None when the path belongs to the engine."""
    if (separate := separate_program(path)) is not None:
        return separate
    if path in TRIGGER_FILES or path.startswith(TRIGGER_PREFIXES):
        return everything(path, "steers the build or feeds the golden runs")
    name = path.rsplit("/", 1)[-1]
    if is_cmake_path(path) and not path.startswith(("installer/", "engine/")):
        return everything(path, "build definition outside the engine")
    if path.startswith(DOC_PREFIXES) or path in DOC_FILES or name.endswith(".md"):
        return Verdict(path, "documentation or repository metadata: gates only", cls="C0")
    if path in CONFIG_FILES or path.startswith(SCRIPT_PREFIXES + TEST_DATA_PREFIXES):
        return Verdict(
            path,
            "script or tool that feeds no golden check: gates and Python tests",
            cls="C1",
            python=True,
            app_tools_eval=is_app_tools_path(path),
        )
    if path.startswith("installer/"):
        engine_tests = engine_tests_compiling(path)
        why = "installer: its own build and tests, no engine output"
        if engine_tests:
            why += "; also compiled into the engine unit tests " + ", ".join(engine_tests)
        return Verdict(path, why, cls="C2", installer=True, unit=engine_tests)
    if not path.startswith("engine/"):
        return everything(path, "unknown kind of file")
    return None


def extras(verdict: Verdict, path: str) -> Verdict:
    names = parts(path)
    verdict.compute = verdict.compute or bool(COMPUTE_PATHS.match(path))
    verdict.long_context = bool(names & LONG_CONTEXT)
    verdict.pressure = bool(names & PRESSURE)
    verdict.stash = bool(names & STASH) and path.startswith("engine/server/")
    verdict.app_tools_eval = is_app_tools_path(path)
    return verdict


TEST_DIR = re.compile(r"^engine/(?:testing/|(?:.+/)?tests/)")  # shared test helpers and every module's tests


def is_test_path(path: str) -> bool:
    return bool(TEST_DIR.match(path))


def engine_class(path: str, device: bool) -> str:
    if is_test_path(path):
        return "C1"
    if device:
        return "C5"
    return "C2" if OFF_HOT_PATH.match(path) else "C3"


@dataclass
class ProfilePlan:
    """Hardware profiles and commit statuses a change affects, derived from paths."""

    backends: list[str]
    profiles: list[str]
    hw_statuses: list[str]
    counter_candidate: str | None
    shared_code: bool


def _engine_profile_scope(path: str) -> tuple[str, str | None]:
    """Return (scope, backend) for a path inside engine/."""
    if is_test_path(path):
        return ("none", None)
    if path.startswith("engine/backends/"):
        rest = path.removeprefix("engine/backends/")
        if "/" not in rest:
            return ("shared", None)
        backend = rest.split("/", 1)[0]
        return ("backend", backend) if backend in BACKEND_PROFILES else ("none", None)
    if path.startswith(SHARED_ENGINE_PREFIXES + SHARED_ENGINE_APPS + ("engine/third_party/",)):
        return ("shared", None)
    if is_cmake_path(path):
        return ("all", None)
    return ("none", None)


def classify_profile_scope(path: str) -> tuple[str, str | None]:
    """Classify one changed path into none, backend, shared, or all hardware profiles."""
    verdict = outside_engine(path)
    if verdict is not None:
        return ("all", None) if verdict.everything else ("none", None)
    return _engine_profile_scope(path)


def _collect_profile_scopes(paths: list[str], unchanged_cmake: frozenset[str]) -> tuple[set[str], bool, bool]:
    direct: set[str] = set()
    shared = False
    all_hw = False
    for path in paths:
        if path in unchanged_cmake and is_hip_cmake(path):
            continue
        scope, backend = classify_profile_scope(path)
        if scope == "backend" and backend:
            direct.add(backend)
        elif scope == "shared":
            shared = True
        elif scope == "all":
            all_hw = True
    return direct, shared, all_hw


def profile_plan(paths: list[str], unchanged_cmake: frozenset[str] = frozenset()) -> ProfilePlan:
    """Map changed paths to affected backends, hardware profiles, hw/<profile> statuses, and counter-candidate."""
    direct, shared, all_hw = _collect_profile_scopes(paths, unchanged_cmake)
    if shared or all_hw:
        backends = list(BACKEND_PROFILES)
        profiles = list(ALL_PROFILES)
    else:
        backends = [b for b in BACKEND_PROFILES if b in direct]
        profiles = [p for b in backends for p in BACKEND_PROFILES[b]]
    counter = ("hip-gfx1200" if direct == {"metal"} else "metal-m1max") if shared else None
    return ProfilePlan(
        backends=backends,
        profiles=profiles,
        hw_statuses=[f"hw/{p}" for p in profiles],
        counter_candidate=counter,
        shared_code=shared,
    )
