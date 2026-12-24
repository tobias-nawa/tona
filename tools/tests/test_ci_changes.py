# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/ci-changes.sh: which CI areas a pull request touches, and which jobs of the workflows read them."""

import os
import re
import subprocess
from pathlib import Path

import pytest
import tidy

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci-changes.sh"
AREAS = [
    "cpp",
    "shared",
    "hip",
    "cuda",
    "metal",
    "installer",
    "parsers",
    "py",
    "ci",
    "app",
    "mobile",
    "windows",
    "macos",
    "win_release",
]
EVENT_ALL = dict.fromkeys(AREAS, "true")


def run(event: str, base: str = "", head: str = "", cwd: Path = ROOT) -> dict[str, str]:
    # Without GITHUB_OUTPUT: inside CI the test must not add outputs to its own step, and the coverage job runs it as a
    # user that cannot write that file (tee fails, the script exits 1).
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    out = subprocess.run(
        ["bash", str(SCRIPT), event, base, head], cwd=cwd, env=env, capture_output=True, text=True, check=True
    )
    return dict(line.split("=", 1) for line in out.stdout.split())


def changed(tmp_path: Path, *paths: str) -> dict[str, str]:
    """The areas of a pull request that adds `paths` to an empty base commit."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "keep").write_text("x")
    subprocess.run([*git, "add", "keep"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "base"], cwd=tmp_path, check=True)
    for p in paths:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x")
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "head"], cwd=tmp_path, check=True)
    return run("pull_request", "HEAD~1", "HEAD", tmp_path)


def on(areas: dict[str, str]) -> set[str]:
    return {a for a, v in areas.items() if v == "true"}


# path -> the areas it sets (cpp is derived: any of the C++ areas)
CASES = [
    ("docs/contribute/github.md", set()),
    ("README.md", set()),
    ("research/measurements/2026-12-01-x.md", set()),
    ("engine/backends/metal/AGENTS.md", {"metal", "cpp"}),
    ("engine/backends/metal/runner.mm", {"metal", "cpp"}),
    ("engine/backends/metal/CMakeLists.txt", {"metal", "cpp"}),
    ("engine/backends/cuda/runner.cu", {"cuda", "cpp"}),
    ("engine/backends/cuda/tests/test_cuda_plan.cpp", {"cuda", "cpp", "windows", "macos"}),
    ("engine/backends/hip/runtime/mega_init.cpp", {"hip", "cpp"}),
    ("engine/backends/hip/unit_tests.cmake", {"hip", "cpp", "windows", "macos"}),
    ("engine/backends/hip/tests/test_poll_budget.cpp", {"hip", "cpp", "windows", "macos"}),
    # The build files and registries of the backends are shared
    ("engine/backends/module.cmake", {"shared", "cpp", "py", "windows", "macos"}),
    ("engine/backends/builtin.h", {"shared", "cpp", "py"}),
    ("engine/backends/auto_order.txt", {"shared", "cpp", "py"}),
    ("engine/CMakeLists.txt", {"shared", "cpp", "py", "windows", "macos"}),
    ("engine/core/generator.cpp", {"shared", "cpp", "py"}),
    ("engine/apps/tona_server.cpp", {"shared", "cpp", "py"}),
    ("engine/server/api.cpp", {"shared", "cpp", "py"}),
    ("engine/third_party/httplib.h", {"shared", "cpp", "py"}),
    ("engine/gguf/gguf.cpp", {"shared", "cpp", "py"}),
    ("engine/update/minisig.cpp", {"installer", "parsers", "cpp", "py"}),
    ("installer/setup.cpp", {"installer", "cpp", "py"}),
    ("toolchain/rocm-10.1.lock", {"shared", "cpp", "py", "win_release"}),
    ("justfile", {"shared", "cpp", "py"}),
    (".clang-tidy", {"shared", "cpp", "py"}),
    ("data/mini-models/expected/cpu.json", {"shared", "cpp", "py"}),
    ("release/main.pub", {"shared", "cpp", "py", "win_release"}),
    ("release/licenses/openssl-LICENSE.txt", {"win_release"}),
    ("scripts/fuzz.sh", {"shared", "cpp", "py"}),
    ("CMakeLists.txt", {"shared", "cpp", "py", "windows", "macos"}),
    ("tools/make_mini_model.py", {"py"}),
    ("scripts/ab.py", {"py"}),
    ("scripts/ci-windows-toolchain.ps1", {"ci", "py", "win_release"}),
    ("scripts/pr-base.sh", {"ci", "shared", "cpp", "py"}),
    ("scripts/ci-openssl4.sh", {"ci", "shared", "cpp", "py"}),
    ("tools/check_hardening.py", {"ci", "py"}),
    ("engine/cmake/hardening.cmake", {"ci", "shared", "cpp", "py", "windows", "macos"}),
    ("engine/client/tests/data/release-notes.md", {"shared", "cpp", "py"}),
    ("scripts/test-backup-containers.sh", {"app", "shared", "cpp", "py"}),
    ("tools/fullstack_e2e.py", {"app", "py"}),
    ("tools/gen_app_icons.py", {"macos", "installer", "shared", "cpp", "py"}),
    ("tools/gen_installer_data.py", {"installer", "shared", "cpp", "py"}),
    ("tools/gen_offer_data.py", {"installer", "shared", "cpp", "py"}),
    ("scripts/release-build-windows.sh", {"shared", "cpp", "py", "windows", "win_release"}),
    ("scripts/release-common.sh", {"shared", "cpp", "py", "win_release"}),
    ("scripts/release_manifest.py", {"py", "win_release"}),
    ("scripts/release_notes.py", {"py", "win_release"}),
    ("scripts/release_sbom.py", {"py", "win_release"}),
    ("scripts/release_imports.py", {"py", "win_release"}),
    ("scripts/ci-openssl-windows.sh", {"shared", "cpp", "py", "windows", "win_release"}),
    ("scripts/ci-libomp-windows.sh", {"shared", "cpp", "py", "windows", "win_release"}),
    ("scripts/install.ps1", {"py", "windows"}),
    ("app/ui/index.html", {"app", "py"}),
    ("data/contracts/sync.schema.json", {"app", "py"}),
    ("toolchain/go.toml", {"app", "shared", "cpp", "py", "win_release"}),
    ("toolchain/pdfium.toml", {"app", "shared", "cpp", "py", "win_release"}),
    ("scripts/pdfium.sh", {"app", "shared", "cpp", "py"}),
    (".github/CODEOWNERS", {"py"}),
    (".github/workflows/tests.yml", {"ci", "py", "win_release"}),
    (".github/workflows/release.yml", {"ci", "py", "win_release"}),
    (".github/workflows/check.yml", {"py"}),
    (".github/workflows/pr-meta.yml", {"py"}),
    (".github/workflows/mobile.yml", {"py"}),
    (".github/codeql/codeql-config.yml", {"ci", "py"}),
    (".pre-commit-config.yaml", {"py"}),
    ("tools/gates/layers.py", {"py"}),
    ("tools/gates/tidy.py", {"shared", "cpp", "py"}),
    ("tools/gates/coverage_gate.py", {"shared", "cpp", "py"}),
    ("tools/gates/coverage-floor.json", {"shared", "cpp", "py"}),
    ("tools/gates/openmp.py", {"shared", "cpp", "py"}),
    # A path no rule names is shared: a new directory never skips a job by accident
    ("engine/newmodule/x.cpp", {"shared", "cpp", "py"}),
    ("brand-new-dir/file.txt", {"shared", "cpp", "py"}),
    ("Dockerfile", {"shared", "cpp", "py"}),
    # Platform files start the platform jobs on a pull request (#263); backends and documentation keep their own areas
    ("engine/base/mem_win32.h", {"shared", "cpp", "py", "windows"}),
    ("engine/base/io/uring_win32.cpp", {"shared", "cpp", "py", "windows"}),
    ("engine/update/proc_win32.cpp", {"installer", "parsers", "cpp", "py", "windows"}),
    ("installer/tests/test_windows.cpp", {"installer", "cpp", "py", "windows"}),
    ("installer/core/hw/hw_macos.cpp", {"installer", "cpp", "py", "macos"}),
    ("installer/modules/metal_apple.cpp", {"installer", "cpp", "py", "macos"}),
    ("engine/base/mem_macos.h", {"shared", "cpp", "py", "macos"}),
    ("engine/macos_openmp.cmake", {"shared", "cpp", "py", "windows", "macos"}),
    ("installer/CMakeLists.txt", {"installer", "cpp", "py", "windows", "macos"}),
    ("docs/use/windows.md", set()),
    ("docs/use/macos.md", set()),
    ("app/internal/notes/nofollow_windows.go", {"app", "py"}),
    ("tools/hw_win32.py", {"py"}),
    # Mobile companion apps run in mobile.yml and never trigger shared/C++/Python engine builds
    ("mobile/README.md", {"mobile"}),
    ("mobile/android/app/src/main/java/dev/tona/mobile/MainActivity.kt", {"mobile"}),
    ("mobile/android/app/build.gradle.kts", {"mobile"}),
    ("mobile/ios/Sources/TonaCore/Client.swift", {"mobile"}),
    ("mobile/ios/project.yml", {"mobile"}),
]


@pytest.mark.parametrize(("path", "expected"), CASES, ids=[c[0] for c in CASES])
def test_areas_of_one_path(tmp_path, path, expected):
    assert on(changed(tmp_path, path)) == expected


def commit_files(tmp_path: Path, base: dict[str, str], head: dict[str, str]) -> dict[str, str]:
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    for step, files in (("base", base), ("head", head)):
        for p, text in files.items():
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / p).write_text(text)
        subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
        subprocess.run([*git, "commit", "-qm", step, "--allow-empty"], cwd=tmp_path, check=True)
    return run("pull_request", "HEAD~1", "HEAD", tmp_path)


def test_a_hip_header_that_a_host_test_includes_starts_the_platform_jobs(tmp_path):
    test = 'int main() {}\n#include "backends/hip/platform/poll.h"\n'
    got = commit_files(
        tmp_path,
        {"engine/backends/hip/tests/test_poll.cpp": test, "engine/backends/hip/platform/poll.h": "// a\n"},
        {"engine/backends/hip/platform/poll.h": "// b\n"},
    )
    assert on(got) == {"hip", "cpp", "windows", "macos"}


def test_a_hip_header_no_host_test_includes_stays_in_its_area(tmp_path):
    got = commit_files(
        tmp_path,
        {"engine/backends/hip/tests/test_poll.cpp": "int main() {}\n", "engine/backends/hip/runtime/mega.h": "// a\n"},
        {"engine/backends/hip/runtime/mega.h": "// b\n"},
    )
    assert on(got) == {"hip", "cpp"}


def test_workflow_change_is_ci(tmp_path):
    assert changed(tmp_path, ".github/workflows/fuzz.yml")["ci"] == "true"


def test_mixed_change_is_the_union(tmp_path):
    got = on(changed(tmp_path, "engine/backends/metal/runner.mm", "engine/backends/cuda/runner.cu", "docs/x.md"))
    assert got == {"metal", "cuda", "cpp"}


def test_shared_with_a_backend_stays_shared(tmp_path):
    assert {"shared", "hip"} <= on(changed(tmp_path, "engine/core/a.cpp", "engine/backends/hip/b.cpp"))


def test_rename_out_of_a_backend_counts_the_old_path(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "engine/backends/hip").mkdir(parents=True)
    (tmp_path / "engine/backends/hip/a.cpp").write_text("int a;\n" * 20)
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "base"], cwd=tmp_path, check=True)
    (tmp_path / "engine/core").mkdir(parents=True)
    (tmp_path / "engine/backends/hip/a.cpp").rename(tmp_path / "engine/core/a.cpp")
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "head"], cwd=tmp_path, check=True)
    assert {"shared", "hip"} <= on(run("pull_request", "HEAD~1", "HEAD", tmp_path))


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_other_events_turn_every_area_on(event):
    assert run(event) == EVENT_ALL


def test_usage_error():
    assert subprocess.run(["bash", str(SCRIPT)], capture_output=True, check=False).returncode == 2


# The jobs read what the script writes


def job_conditions(workflow: str) -> dict[str, str]:
    text = (ROOT / f".github/workflows/{workflow}.yml").read_text(encoding="utf-8")
    jobs = text.split("\njobs:\n", 1)[1]
    found = {}
    for m in re.finditer(r"^  ([A-Za-z0-9_-]+):\n((?:(?!^  \S).*\n)*)", jobs, re.MULTILINE):
        cond = re.search(r"^    if: (.*)$", m.group(2), re.MULTILINE)
        if cond:
            found[m.group(1)] = cond.group(1)
    return found


def areas_read(cond: str) -> set[str]:
    return set(re.findall(r"needs\.changes\.outputs\.(\w+) == 'true'", cond))


def areas_referenced(cond: str) -> set[str]:
    return set(re.findall(r"needs\.changes\.outputs\.(\w+) [!=]= 'true'", cond))


# What each job builds or tests on a pull request (the table at the top of tests.yml); `ci` starts every job, and a push
# to main turns every area on, so main runs all of them (#263). `coverage-py` is the fast PR-only complement of
# `coverage` when only Python/app areas change (on main, `coverage` already runs Python coverage).
EXPECTED = {
    "engine-cpu-tests": {"shared", "hip", "cuda", "installer"},
    "clang-tidy": {"shared", "hip", "cuda", "installer"},
    "mini-tokens": {"shared", "py"},
    "e2e-cpu": {"shared", "installer", "py"},
    "ubuntu-no-gpu": {"shared", "hip", "installer"},
    "lint-tidy": {"shared", "hip", "installer"},
    "coverage": {"shared", "hip", "cuda", "installer"},
    "ui-app": {"app"},
    "app-windows": {"app"},
    "backup-remote-integration": {"app"},
    "fullstack-e2e": {"shared", "app"},
    "engine-sanitizers": {"parsers"},
    "engine-openssl4": {"installer"},
    "hardening": set(),
    "engine-macos": {"metal", "macos"},
    "engine-windows": {"installer", "windows"},
    "engine-windows-cuda": {"cuda", "windows"},
    "engine-windows-hip": {"shared", "hip", "windows", "installer"},
    "release-build-windows": {"win_release"},
}
LINUX_TIER = {"engine-cpu-tests", "clang-tidy", "mini-tokens", "e2e-cpu", "ubuntu-no-gpu", "lint-tidy"}
LINUX_TIER |= {"coverage", "fullstack-e2e"}
# The one platform job that a shared-code change starts: the Windows HIP build compiles the host sources with another
# compiler (#1307 was a break in engine/client that only that compiler reported)
SHARED_PLATFORM_JOB = {"engine-windows-hip"}


def test_tests_jobs_read_the_areas_of_the_table():
    conds = job_conditions("tests")
    for job, areas in EXPECTED.items():
        assert areas_read(conds[job]) == areas | {"ci"}, job
    assert {j for j in conds if j not in EXPECTED and j not in {"coverage-py", "tests-ok", "main-health"}} == set()


def test_coverage_py_complements_full_coverage():
    conds = job_conditions("tests")
    cov_py = conds["coverage-py"]
    assert areas_read(cov_py) == {"py"}
    negated = set(re.findall(r"needs\.changes\.outputs\.(\w+) != 'true'", cov_py))
    assert negated == EXPECTED["coverage"] | {"ci"}
    assert "!github.event.pull_request.draft" in cov_py


def test_shared_code_starts_only_the_linux_tier_on_a_pull_request():
    conds = job_conditions("tests")
    assert {j for j in EXPECTED if "shared" in areas_read(conds[j])} == LINUX_TIER | SHARED_PLATFORM_JOB


def test_every_job_runs_on_main():
    # A push turns every area on (test_other_events_turn_every_area_on), and every job except coverage-py reads `ci`
    # (on main, `coverage` already runs full C++ and Python coverage)
    skip_on_main = {"coverage-py", "tests-ok", "main-health"}
    assert all("ci" in areas_read(c) for j, c in job_conditions("tests").items() if j not in skip_on_main)


def test_clang_tidy_lints_the_change_on_a_pull_request_and_everything_on_main():
    text = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert 'base=$(git show "refs/remotes/origin/${BASE_REF}:scripts/pr-base.sh"' in text
    assert 'scope=(--base "$base")' in text
    assert "scope=(--all)" in text
    assert "workflow_dispatch:" in text.split("\njobs:\n", 1)[0]


def test_workflows_run_change_classifier_from_trusted_base_branch():
    for wf in ("tests", "fuzz", "check"):
        text = (ROOT / f".github/workflows/{wf}.yml").read_text(encoding="utf-8")
        assert 'git show "refs/remotes/origin/${BASE_REF}:scripts/pr-base.sh"' in text, wf
        assert 'git show "refs/remotes/origin/${BASE_REF}:scripts/ci-changes.sh"' in text, wf


def test_security_and_meta_gates_run_from_trusted_base_branch():
    check = (ROOT / ".github/workflows/check.yml").read_text(encoding="utf-8")
    assert 'git show "refs/remotes/origin/${BASE_REF}:tools/gates/commit_trailers.py"' in check
    assert 'git show "refs/remotes/origin/${BASE_REF}:tools/gates/protected_patterns.py"' in check
    assert 'git show "refs/remotes/origin/${BASE_REF}:tools/gates/agent_config.py"' in check
    assert "python3 tools/gates/commit_trailers.py" not in check
    assert "python3 tools/gates/agent_config.py" not in check

    pr_meta = (ROOT / ".github/workflows/pr-meta.yml").read_text(encoding="utf-8")
    assert 'git show "refs/remotes/origin/${BASE_REF}:scripts/pr-base.sh"' in pr_meta
    assert 'git show "refs/remotes/origin/${BASE_REF}:tools/select_rules.py"' in pr_meta
    assert 'git show "refs/remotes/origin/${BASE_REF}:tools/gates/${f}"' in pr_meta
    assert "prior_art.py" in pr_meta and "pr_text.py" in pr_meta and "pr_title.py" in pr_meta

    codeql = (ROOT / ".github/workflows/codeql.yml").read_text(encoding="utf-8")
    assert 'git show "refs/remotes/origin/${BASE_REF}:.github/codeql/codeql-config.yml"' in codeql


def test_draft_guards_stay():
    conds = job_conditions("tests")
    quick = {"engine-cpu-tests", "clang-tidy", "mini-tokens", "ui-app"}
    for job in EXPECTED:
        assert ("!github.event.pull_request.draft" in conds[job]) == (job not in quick), job
    assert "!github.event.pull_request.draft" in conds["coverage-py"]
    assert "!github.event.pull_request.draft" in job_conditions("fuzz")["fuzz"]


def test_fuzz_and_installer_jobs():
    assert areas_read(job_conditions("fuzz")["fuzz"]) == {"shared", "parsers", "app", "ci"}
    assert areas_read(job_conditions("check")["installer"]) == {"shared", "installer", "ci"}


def test_mobile_workflow_watches_contracts_syncstore_and_httpx():
    text = (ROOT / ".github/workflows/mobile.yml").read_text(encoding="utf-8")
    push_block = text.split("  push:\n", 1)[1].split("\npermissions:", 1)[0]
    changes_block = text.split("  changes:\n", 1)[1].split("  android-tests:\n", 1)[0]
    for pattern in ("data/contracts/", "app/internal/syncstore/", "app/internal/httpx/"):
        assert f'"{pattern}**"' in push_block, f"expected {pattern}** in push paths"
        assert f"{pattern}*" in changes_block, f"expected {pattern}* in mobile changes job"
    assert 'git show "refs/remotes/origin/${BASE_REF}:scripts/pr-base.sh"' in changes_block


def test_every_area_a_job_reads_is_an_output_of_its_changes_job():
    for wf in ("tests", "fuzz", "check"):
        text = (ROOT / f".github/workflows/{wf}.yml").read_text(encoding="utf-8")
        outputs = set(re.findall(r"^      (\w+): \$\{\{ steps\.areas\.outputs\.\1 \}\}$", text, re.MULTILINE))
        read = set().union(*(areas_referenced(c) for c in job_conditions(wf).values()))
        assert read <= outputs, f"{wf}: {read - outputs}"
        assert outputs <= set(AREAS), wf


def test_non_ascii_paths_are_classified_with_quotepath_enabled(tmp_path):
    git = [
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "-c",
        "commit.gpgsign=false",
    ]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    subprocess.run([*git, "config", "core.quotePath", "true"], cwd=tmp_path, check=True)
    (tmp_path / "keep").write_text("x")
    subprocess.run([*git, "add", "keep"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "base"], cwd=tmp_path, check=True)
    for rel in (".github/codeql/evilé.yml", ".claude/hooks/xé.sh", "café/AGENTS.md"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x\n")
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "head"], cwd=tmp_path, check=True)
    assert on(run("pull_request", "HEAD~1", "HEAD", tmp_path)) == {"ci", "py"}


@pytest.mark.parametrize(
    ("rel", "area"),
    [
        ('.github/codeql/ci"quote\tnameé.yml', "ci"),
        ('app/ui/tab\t"file"é.js', "app"),
        ('engine/backends/metal/k"a\tbé.mm', "metal"),
    ],
)
def test_quoted_tab_and_non_ascii_paths_activate_areas(tmp_path, rel, area):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    subprocess.run([*git, "config", "core.quotePath", "true"], cwd=tmp_path, check=True)
    (tmp_path / "keep").write_text("x")
    subprocess.run([*git, "add", "keep"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "base"], cwd=tmp_path, check=True)
    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / rel).write_text("x\n")
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "head"], cwd=tmp_path, check=True)
    assert run("pull_request", "HEAD~1", "HEAD", tmp_path)[area] == "true"


def test_invalid_base_ref_exits_nonzero(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "keep").write_text("x")
    subprocess.run([*git, "add", "keep"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "base"], cwd=tmp_path, check=True)
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_OUTPUT"}
    res = subprocess.run(
        ["bash", str(SCRIPT), "pull_request", "0" * 40, "HEAD"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0


def test_every_tidy_platform_only_entry_triggers_its_platform_area(tmp_path):
    for idx, entry in enumerate(tidy.PLATFORM_ONLY["Windows"]):
        rel = f"{entry}x.cpp" if entry.endswith("/") else entry
        sub = tmp_path / f"win_{idx}"
        sub.mkdir()
        areas = changed(sub, rel)
        assert areas["windows"] == "true", f"{rel} did not set windows=true"
    for idx, entry in enumerate(tidy.PLATFORM_ONLY["Darwin"]):
        rel = f"{entry}x.mm" if entry.endswith("/") else entry
        sub = tmp_path / f"mac_{idx}"
        sub.mkdir()
        areas = changed(sub, rel)
        assert areas["macos"] == "true" or areas["metal"] == "true", f"{rel} did not set macos=true or metal=true"


@pytest.mark.parametrize(
    ("path", "expected_area"),
    [
        ("engine/client/window/window_win.cpp", "windows"),
        ("engine/client/foo_win_dpi.cpp", "windows"),
        ("engine/apps/tona.manifest", "windows"),
        ("engine/apps/tona_bench.cpp", "windows"),
        ("engine/apps/tona_bench.cpp", "macos"),
        ("engine/client/foo_mac.cpp", "macos"),
        ("engine/base/io/uring_pread.cpp", "macos"),
        ("engine/apps/tona_width_nll.cpp", "macos"),
        ("engine/cpu/experts/experts_unsupported.cpp", "macos"),
    ],
)
def test_platform_only_engine_sources_trigger_platform_jobs(tmp_path, path, expected_area):
    assert changed(tmp_path, path)[expected_area] == "true"


@pytest.mark.parametrize(
    ("path", "expected_areas", "runs_win_release"),
    [
        ("tools/gates/layers.py", {"py"}, False),
        (".pre-commit-config.yaml", {"py"}, False),
        ("installer/setup.cpp", {"installer", "cpp", "py"}, False),
        ("engine/backends/cuda/runner.cu", {"cuda", "cpp"}, False),
        (".github/workflows/check.yml", {"py"}, False),
        ("scripts/release-build-windows.sh", {"shared", "cpp", "py", "windows", "win_release"}, True),
    ],
)
def test_scoped_win_release_and_gate_classification(tmp_path, path, expected_areas, runs_win_release):
    got = on(changed(tmp_path, path))
    assert got == expected_areas
    rel_areas = areas_read(job_conditions("tests")["release-build-windows"])
    assert bool(got & rel_areas) is runs_win_release


def test_check_gates_always_runs_without_area_filter():
    assert "gates" not in job_conditions("check")
