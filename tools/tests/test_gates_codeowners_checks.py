# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for backend instruction-file reclaim and CMake build-script checks in codeowners.py."""

import re
from pathlib import Path

import agent_config
import codeowners
import protected_patterns
from conftest import commit_all, write

ROOT = Path(__file__).resolve().parents[2]
REAL = (ROOT / ".github/CODEOWNERS").read_text(encoding="utf-8")
M = codeowners.MAINTAINER


def _owners(text: str, path: str) -> list[str]:
    rules, problems = codeowners.parse(text)
    assert problems == []
    return codeowners.owners_of(path, rules)


def test_delegated_cuda_backend_reclaims_all_instruction_files_at_any_depth():
    delegated = REAL.replace(f"/engine/backends/cuda/                     {M}", "/engine/backends/cuda/ @someone")
    assert _owners(delegated, "engine/backends/cuda/runner.cu") == ["@someone"]
    for rel in (
        "engine/backends/cuda/GEMINI.md",
        "engine/backends/cuda/SKILL.md",
        "engine/backends/cuda/models/AGENTS.md",
        "engine/backends/cuda/models/CLAUDE.md",
        "engine/backends/cuda/sub/GEMINI.md",
        "engine/backends/cuda/sub/SKILL.md",
        "engine/backends/cuda/sub/AGENTS.override.md",
        "engine/backends/cuda/sub/CLAUDE.local.md",
    ):
        assert _owners(delegated, rel) == [M], rel
    assert codeowners.check(delegated, ["engine/backends/cuda/runner.cu"]) == []


def test_backend_instruction_check_catches_top_level_and_nested_shadowing():
    # Moving GEMINI.md above /engine/backends/cuda/ is caught even while cuda is still owned by MAINTAINER.
    moved = f"GEMINI.md {M}\n" + REAL.replace(f"GEMINI.md                                  {M}\n", "")
    problems = codeowners.check(moved, [])
    assert any("engine/backends/cuda/GEMINI.md: would lose" in p for p in problems)
    assert any("engine/backends/cuda/sub/GEMINI.md: would lose" in p for p in problems)

    # Appending a delegated backend below the reclaim block catches every canonical instruction file at both depths.
    appended = REAL + "/engine/backends/foo/ @someone\n"
    appended_problems = codeowners.check(appended, [])
    for fname in protected_patterns.INSTRUCTION_FILENAMES:
        assert any(f"engine/backends/foo/{fname}: owned by @someone" in p for p in appended_problems)
        assert any(f"engine/backends/foo/sub/{fname}: owned by @someone" in p for p in appended_problems)


def test_instruction_filenames_and_lower_set_stay_in_sync():
    assert {n.lower() for n in protected_patterns.INSTRUCTION_FILENAMES} == (
        protected_patterns.INSTRUCTION_FILENAMES_LOWER
    )


def test_extract_cmake_build_scripts_parses_custom_commands_and_ignores_comments_and_tests():
    cmake = """
# add_custom_command(COMMAND python tools/commented_out.py)
add_custom_command(
    OUTPUT ${OUT}
    COMMAND ${Python3_EXECUTABLE} -I ${TONA_REPO_DIR}/tools/gen_offer_data.py ${OUT}
    DEPENDS ${TONA_REPO_DIR}/tools/gen_offer_data.py
    COMMENT "Generate (offer) data"
)
add_custom_target(custom_gen
    COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/helper_build.sh --flag
)
execute_process(COMMAND python3 ${PROJECT_SOURCE_DIR}/../tools/sub/probe.py)
add_test(NAME unit_py COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/../tools/cpu_backend_check.py)
"""
    assert codeowners.extract_cmake_build_scripts(cmake) == [
        "tools/gen_offer_data.py",
        "scripts/helper_build.sh",
        "tools/sub/probe.py",
    ]


def test_live_repo_cmake_build_scripts_are_protected():
    tracked = codeowners.tracked(str(ROOT))
    assert codeowners.check_cmake_build_scripts(REAL, ROOT, tracked) == []
    discovered: set[str] = set()
    for rel in tracked:
        if Path(rel).name == "CMakeLists.txt" or rel.endswith(".cmake"):
            discovered.update(codeowners.extract_cmake_build_scripts((ROOT / rel).read_text(encoding="utf-8")))
    assert {"tools/gen_installer_data.py", "tools/gen_offer_data.py", "tools/gen_app_icons.py"} <= discovered


def test_unprotected_cmake_build_script_is_caught_by_gate_and_main(repo, capsys):
    write(repo, ".github/CODEOWNERS", REAL)
    write(
        repo,
        "installer/extra.cmake",
        "add_custom_command(OUTPUT x.cpp COMMAND python3 ${REPO}/tools/unprotected_gen.py x.cpp)\n",
    )
    commit_all(repo)
    problems = codeowners.check_cmake_build_scripts(REAL, repo, ["installer/extra.cmake", "missing/gone.cmake"])
    assert any("tools/unprotected_gen.py: invoked by installer/extra.cmake, owned by nobody" in p for p in problems)
    assert any(
        "tools/unprotected_gen.py: invoked by installer/extra.cmake, not classified by tools/gates/agent_config.py" in p
        for p in problems
    )
    assert codeowners.main() == 1
    assert "tools/unprotected_gen.py" in capsys.readouterr().err

    # Protected build script passes main().
    write(
        repo,
        "installer/extra.cmake",
        "add_custom_command(OUTPUT x.cpp COMMAND python3 ${REPO}/tools/gen_offer_data.py x.cpp)\n",
    )
    commit_all(repo)
    assert codeowners.main() == 0


def test_protected_ci_install_and_service_scripts_are_owned_and_classified():
    scripts = protected_patterns.PROTECTED_CI_INSTALL_SERVICE_SCRIPTS
    assert len(scripts) == 13
    for rel in scripts:
        assert (ROOT / rel).is_file(), f"missing tracked script {rel}"
        assert rel in codeowners.PROTECTED
        assert _owners(REAL, rel) == [M], rel
        assert agent_config.classify(rel), f"{rel} missing from agent_config"
    # Dropping any script protection rule from CODEOWNERS is caught immediately.
    for rule_line, expected_path in (
        (f"/scripts/install-local.sh                  {M}\n", "scripts/install-local.sh"),
        (f"/scripts/tona-service.sh                   {M}\n", "scripts/tona-service.sh"),
        (f"/scripts/test-*.sh                         {M}\n", "scripts/test-mobile-wire.sh"),
        (f"/scripts/fuzz.sh                           {M}\n", "scripts/fuzz.sh"),
        (f"/scripts/build-*.sh                        {M}\n", "scripts/build-fresh.sh"),
    ):
        assert rule_line in REAL
        problems = codeowners.check(REAL.replace(rule_line, ""), [])
        assert any(f"{expected_path}: owned by nobody" in p for p in problems)


def test_pre_commit_codeowners_hook_matches_cmake_files():
    cfg = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    raw_regex = codeowners._extract_hook_files_regex(cfg, "codeowners")
    assert raw_regex is not None
    hook_re = re.compile(raw_regex)

    for path in (
        "CMakeLists.txt",
        "engine/CMakeLists.txt",
        "installer/CMakeLists.txt",
        "engine/gguf/module.cmake",
        "sub/CMAKELISTS.TXT",
        "sub/EXAMPLE.CMAKE",
    ):
        assert hook_re.search(path), f"codeowners files regex missed {path}"

    for unrelated in ("engine/core/backend.cpp", "engine/CMakeLists.txt.bak", "engine/foo_CMakeLists.txt"):
        assert not hook_re.search(unrelated), f"codeowners files regex unexpectedly matched {unrelated}"

    assert codeowners.check_pre_commit_sync(cfg) == []
    drifted = cfg.replace(r"|(^|/)(?i:CMakeLists\.txt|[^/]+\.cmake)$", "")
    assert drifted != cfg
    probs = codeowners.check_pre_commit_sync(drifted)
    assert any("engine/CMakeLists.txt" in p for p in probs)
    assert any("engine/gguf/module.cmake" in p for p in probs)
