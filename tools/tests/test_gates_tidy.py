# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import json
import stat
import subprocess
import sys

import pytest
import tidy
import tidy_graph
from conftest import commit_all, git, write

# The venv follows the python3 of whoever ran setup.sh; the gate finds the toolchain under any Python version
LLVM_BIN = "work/rocm-10.1/lib/python3.12/site-packages/_rocm_sdk_core/lib/llvm/bin"


def test_pick_base_prefers_the_requested_ref(repo):
    write(repo, "a.txt")
    commit_all(repo)
    assert tidy.pick_base(None) == "main"
    assert tidy.pick_base("HEAD") == "HEAD"
    with pytest.raises(SystemExit) as stop:
        tidy.pick_base("no-such-ref")
    assert stop.value.code == 2


def test_changed_files_include_uncommitted_and_untracked(repo):
    write(repo, "keep.cpp")
    write(repo, "edit.cpp")
    commit_all(repo)
    git(repo, "checkout", "-q", "-b", "topic")
    write(repo, "edit.cpp", "// changed\n")
    commit_all(repo)
    write(repo, "keep.cpp", "// uncommitted\n")
    write(repo, "fresh.cpp")
    assert tidy.changed_files("main") == ["edit.cpp", "fresh.cpp", "keep.cpp"]


def test_lintable_needs_a_tree_a_suffix_and_an_existing_file(repo):
    for name in ("engine/a.cpp", "installer/b.h", "engine/third_party/c.cpp", "tools/d.cpp", "engine/e.txt"):
        write(repo, name)
    names = [
        "engine/a.cpp",
        "installer/b.h",
        "engine/third_party/c.cpp",
        "tools/d.cpp",
        "engine/e.txt",
        "engine/gone.cpp",
    ]
    assert tidy.lintable(names) == ["engine/a.cpp", "installer/b.h"]


def test_lintable_leaves_out_sources_of_another_platform_and_says_so(repo, monkeypatch, capsys):
    for name in ("engine/a.cpp", "engine/backends/metal/m.cpp"):
        write(repo, name)
    monkeypatch.setattr(tidy, "OTHER_PLATFORM", ("engine/backends/metal/",))
    assert tidy.lintable(["engine/a.cpp", "engine/backends/metal/m.cpp"]) == ["engine/a.cpp"]
    assert "engine/backends/metal/m.cpp" in capsys.readouterr().err
    monkeypatch.setattr(tidy, "OTHER_PLATFORM", ())
    assert tidy.lintable(["engine/a.cpp", "engine/backends/metal/m.cpp"]) == [
        "engine/a.cpp",
        "engine/backends/metal/m.cpp",
    ]


def test_database_choice_with_overrides():
    assert tidy.database_for("engine/a.cpp", {}) == "work/build/engine"
    assert tidy.database_for("installer/a.cpp", {"installer/": "other"}) == "other"
    assert tidy.database_for("engine/a.cpp", {"engine/": None}) == "work/build/engine"


def write_database(repo, files, db="work/build/engine"):
    entries = [{"file": str(repo / f), "directory": str(repo), "command": "c++ x"} for f in files]
    write(repo, f"{db}/compile_commands.json", json.dumps(entries))


def test_missing_database_is_an_error(repo):
    with pytest.raises(SystemExit) as stop:
        tidy.database_files("work/build/engine")
    assert stop.value.code == 2


def test_check_database(repo):
    write(repo, "engine/a.cpp")
    write_database(repo, ["engine/a.cpp"])
    tidy.check_database("work/build/engine", ["engine/a.cpp"])
    with pytest.raises(SystemExit):  # the file is not in the database: it would be linted by nothing
        tidy.check_database("work/build/engine", ["engine/b.cpp"])
    write(repo, "work/build/engine/compile_commands.json", json.dumps([{"file": "/elsewhere/a.cpp"}]))
    with pytest.raises(SystemExit):  # a database of another checkout
        tidy.check_database("work/build/engine", ["engine/a.cpp"])


def test_a_source_that_needs_a_llamacpp_build_is_left_out_when_not_configured(repo, capsys):
    ggml = "engine/gguf/tests/test_dequant_ggml.cpp"
    write(repo, "engine/a.cpp")
    write_database(repo, ["engine/a.cpp"])
    assert tidy.without_llamacpp_only("work/build/engine", ["engine/a.cpp", ggml]) == ["engine/a.cpp"]
    assert "needs a llama.cpp build" in capsys.readouterr().err
    write_database(repo, ["engine/a.cpp", ggml])  # configured with the llama.cpp build: linted
    assert tidy.without_llamacpp_only("work/build/engine", ["engine/a.cpp", ggml]) == ["engine/a.cpp", ggml]


def test_gpu_inkling_forward_test_is_optional_and_a_missing_normal_file_still_fails(repo, capsys):
    gpu_test = "engine/backends/hip/tests/inkling/test_gpu_inkling_forward.cpp"
    for f in (gpu_test, "engine/a.cpp", "engine/b.cpp"):
        write(repo, f)
    write_database(repo, ["engine/a.cpp"])  # configured without HIP and the model: neither the test nor b.cpp is listed
    kept = tidy.without_unlisted_optional("work/build/engine", [gpu_test, "engine/a.cpp", "engine/b.cpp"])
    assert kept == ["engine/a.cpp", "engine/b.cpp"]
    assert "configured without HIP and the Inkling model" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # a file that should be in the database still fails
        tidy.check_database("work/build/engine", kept)


def test_include_graph(repo):
    write(repo, "engine/util.h")
    write(repo, "engine/mid.h", '#include "util.h"\n')
    write(repo, "engine/a.cpp", '#include "mid.h"\n#include <vector>\n')
    write(repo, "engine/sub/b.cpp", '#include "util.h"\n')  # found through the tree root, not the own directory
    write(repo, "engine/lonely.h")
    commit_all(repo)
    users = tidy_graph.reverse_includes("engine/")
    assert users["engine/util.h"] == {"engine/mid.h", "engine/sub/b.cpp"}
    assert tidy_graph.including_sources("engine/util.h", "engine/", users) == {"engine/a.cpp", "engine/sub/b.cpp"}
    assert tidy_graph.including_sources("engine/lonely.h", "engine/", users) == set()
    assert tidy_graph.resolve_include(repo, "engine/a.cpp", "mid.h", "engine/") == "engine/mid.h"
    assert tidy_graph.resolve_include(repo, "engine/a.cpp", "missing.h", "engine/") is None


def test_include_graph_covers_objective_cpp_direct_and_transitive(repo):
    write(repo, "engine/backends/metal/base.h")
    write(repo, "engine/backends/metal/mid.h", '#include "base.h"\n')
    write(repo, "engine/backends/metal/direct.mm", '#include "base.h"\n')
    write(repo, "engine/backends/metal/pass.mm", '#include "mid.h"\n')
    write(repo, "engine/backends/metal/notes.txt", '#include "base.h"\n')
    commit_all(repo)
    users = tidy_graph.reverse_includes("engine/")
    assert users["engine/backends/metal/base.h"] == {
        "engine/backends/metal/mid.h",
        "engine/backends/metal/direct.mm",
    }
    assert users["engine/backends/metal/mid.h"] == {"engine/backends/metal/pass.mm"}
    assert tidy_graph.including_sources("engine/backends/metal/base.h", "engine/", users) == {
        "engine/backends/metal/direct.mm",
        "engine/backends/metal/pass.mm",
    }
    known = {str(repo / "engine/backends/metal/direct.mm"), str(repo / "engine/backends/metal/pass.mm")}
    sources, orphans = tidy.plan_sources(["engine/backends/metal/base.h"], known)
    assert sources == ["engine/backends/metal/direct.mm", "engine/backends/metal/pass.mm"]
    assert orphans == []


def test_reverse_includes_finds_untracked_and_skips_unstaged_deletions(repo):
    write(repo, ".gitignore", "engine/ignored.cpp\n")
    write(repo, "engine/util.h")
    write(repo, "engine/keep.cpp", '#include "util.h"\n')
    write(repo, "engine/deleted.cpp", '#include "util.h"\n')
    commit_all(repo)
    (repo / "engine/deleted.cpp").unlink()
    write(repo, "engine/fresh.cpp", '#include "util.h"\n')
    write(repo, "engine/backends/metal/fresh.mm", '#include "util.h"\n')
    write(repo, "engine/ignored.cpp", '#include "util.h"\n')
    users = tidy_graph.reverse_includes("engine/")
    expected = {"engine/keep.cpp", "engine/fresh.cpp", "engine/backends/metal/fresh.mm"}
    assert users["engine/util.h"] == expected
    assert tidy_graph.including_sources("engine/util.h", "engine/", users) == expected


def test_plan_sources_lints_headers_through_their_includers(repo):
    write(repo, "engine/util.h")
    write(repo, "engine/lonely.h")
    write(repo, "engine/a.cpp", '#include "util.h"\n')
    commit_all(repo)
    known = {str(repo / "engine/a.cpp")}
    sources, orphans = tidy.plan_sources(["engine/util.h", "engine/lonely.h", "engine/a.cpp"], known)
    assert sources == ["engine/a.cpp"] and orphans == ["engine/lonely.h"]


def test_plan_sources_reads_the_tree_once(repo, monkeypatch):
    # One git process per include and a new include map per changed header took longer than the lint itself
    names = [f"engine/h{i}.h" for i in range(20)]
    for name in names:
        write(repo, name, "int f();\n")
    write(repo, "engine/a.cpp", "".join(f'#include "h{i}.h"\n' for i in range(20)))
    commit_all(repo)
    started = []
    real_run = subprocess.run
    monkeypatch.setattr(tidy.subprocess, "run", lambda *a, **k: started.append(a[0]) or real_run(*a, **k))
    sources, orphans = tidy.plan_sources(names, {str(repo / "engine/a.cpp")})
    assert (sources, orphans) == (["engine/a.cpp"], [])
    assert len(started) <= 5, f"{len(started)} processes for {len(names)} headers"


def test_config_dir_is_the_nearest_clang_tidy(repo):
    write(repo, ".clang-tidy")
    write(repo, "engine/backends/hip/.clang-tidy")
    write(repo, "engine/backends/hip/runtime/k.cpp")
    write(repo, "engine/a.cpp")
    assert tidy.config_dir(repo, "engine/backends/hip/runtime/k.cpp") == repo / "engine/backends/hip"
    assert tidy.config_dir(repo, "engine/a.cpp") == repo


def test_small_helpers(repo):
    assert tidy_graph.is_header("a.h") and tidy_graph.is_header("a.hpp") and not tidy_graph.is_header("a.cpp")
    assert tidy.tree_of("installer/x.cpp") == "installer/"
    regex = tidy.file_filter(["engine/a.cpp"])
    assert regex.startswith("^(") and "engine/a\\.cpp" in regex


def test_findings_count_only_in_changed_files(capsys):
    output = "/r/engine/a.cpp:3:5: warning: bad [x]\n/r/engine/other.h:1:1: error: old [y]\nnoise\n"
    assert tidy.own_findings(output, {"/r/engine/a.cpp"}) == {"/r/engine/a.cpp:3:5: warning: bad [x]"}
    with pytest.raises(SystemExit) as stop:
        tidy.own_findings("Error while processing /r/x.cpp", set())
    assert stop.value.code == 2


def test_parse_args(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tidy.py", "--all", "-j", "3", "--base", "main", "a.cpp"])
    args = tidy.parse_args()
    assert args.all and args.j == 3 and args.base == "main" and args.files == ["a.cpp"]


def install_fake_llvm(repo, finding="", exit_code=0):
    """A toolchain whose run-clang-tidy and clang-tidy print a fixed text and exit with exit_code."""
    for tool in ("run-clang-tidy", "clang-tidy"):
        path = write(repo, f"{LLVM_BIN}/{tool}", f"#!/bin/sh\ncat <<'EOF'\n{finding}\nEOF\nexit {exit_code}\n")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["tidy.py", *args])
    monkeypatch.setattr(tidy, "SYSTEM", "Linux")  # the fake toolchain is the ROCm layout
    return tidy.main()


def test_main_without_toolchain_is_an_error_not_a_pass(repo, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch)
    assert stop.value.code == 2


def test_main_without_changed_cpp_files(repo, monkeypatch, capsys):
    write(repo, "a.txt")
    commit_all(repo)
    install_fake_llvm(repo)
    assert run_main(monkeypatch, "--base", "main") == 0
    assert "no changed C++/HIP files" in capsys.readouterr().out


def test_main_reports_findings_of_the_changed_file(repo, monkeypatch, capsys):
    write(repo, "engine/a.cpp", "int main() {}\n")
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])
    install_fake_llvm(repo, f"{repo}/engine/a.cpp:1:1: warning: bad [bugprone-x]")
    assert run_main(monkeypatch, "engine/a.cpp") == 1
    assert "1 finding(s) in 1 changed file(s)" in capsys.readouterr().err


def test_main_passes_on_clean_output(repo, monkeypatch, capsys):
    write(repo, "engine/a.cpp", "int main() {}\n")
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])
    install_fake_llvm(repo)
    assert run_main(monkeypatch, "engine/a.cpp") == 0
    assert "tidy: ok (1 checked)" in capsys.readouterr().out


def test_main_counts_findings_in_the_includers_of_a_changed_header(repo, monkeypatch, capsys):
    # The header now returns a reference; the unchanged source that copies it gets the finding
    write(repo, "engine/util.h", "#pragma once\n")
    write(repo, "engine/a.cpp", '#include "util.h"\n')
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])
    install_fake_llvm(repo, f"{repo}/engine/a.cpp:1:1: warning: copy [performance-x]")
    assert run_main(monkeypatch, "engine/util.h") == 1
    assert "1 finding(s)" in capsys.readouterr().err


def test_main_with_a_header_only_file_lints_it_on_its_own(repo, monkeypatch, capsys):
    write(repo, "engine/lonely.h", "#pragma once\n")
    commit_all(repo)
    write(repo, "engine/a.cpp")
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])
    install_fake_llvm(repo, f"{repo}/engine/lonely.h:1:1: warning: bad [x]")
    assert run_main(monkeypatch, "--all") == 1


def test_a_backend_the_database_is_configured_without_is_left_out_and_named(repo, monkeypatch, capsys):
    for name in ("engine/a.cpp", "engine/backends/cuda/k.cu"):
        write(repo, name)
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])
    write(repo, "work/build/engine/CMakeCache.txt", "TONA_BACKEND_CUDA:BOOL=OFF\n")
    install_fake_llvm(repo)
    assert run_main(monkeypatch, "engine/a.cpp", "engine/backends/cuda/k.cu") == 0
    captured = capsys.readouterr()
    assert "tidy: ok (1 checked)" in captured.out
    assert "-DTONA_BACKEND_CUDA=ON" in captured.err and "engine/backends/cuda/k.cu" in captured.err


def test_a_configured_backend_is_linted_and_must_be_in_the_database(repo, monkeypatch):
    write(repo, "engine/backends/cuda/k.cu")
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])
    write(repo, "work/build/engine/CMakeCache.txt", "TONA_BACKEND_CUDA:BOOL=ON\n")
    install_fake_llvm(repo)
    assert tidy.options_off("work/build/engine") == {}
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, "engine/backends/cuda/k.cu")
    assert stop.value.code == 2  # on, but missing from the database: configure again, never a silent pass


def test_only_skipped_files_is_ok_with_the_note(repo, monkeypatch, capsys):
    write(repo, "engine/backends/cuda/k.cu")
    commit_all(repo)
    install_fake_llvm(repo)
    assert tidy.options_off("work/build/engine") == tidy.OPTIONAL_BACKENDS
    assert run_main(monkeypatch, "engine/backends/cuda/k.cu") == 0
    assert "not linted here" in capsys.readouterr().err


def test_each_platform_leaves_out_what_only_the_other_builds():
    assert "engine/backends/metal/" in tidy.other_platform("Linux")
    assert "engine/backends/hip/" not in tidy.other_platform("Linux")
    assert "engine/backends/hip/" in tidy.other_platform("Darwin")
    assert "engine/backends/metal/" not in tidy.other_platform("Darwin")


def test_objective_cpp_sources_are_lintable(repo, monkeypatch):
    write(repo, "engine/backends/metal/pass.mm")
    monkeypatch.setattr(tidy, "OTHER_PLATFORM", ())
    assert tidy.lintable(["engine/backends/metal/pass.mm"]) == ["engine/backends/metal/pass.mm"]


def test_linux_toolchain_is_the_rocm_one(repo):
    install_fake_llvm(repo)
    tc = tidy.toolchain("Linux", repo)
    assert tc.clang_tidy == repo / LLVM_BIN / "clang-tidy"
    assert tc.run_tidy == [str(repo / LLVM_BIN / "run-clang-tidy")]
    assert tc.extra == []


def test_macos_toolchain_is_the_wheel_with_the_sdk(repo, monkeypatch):
    llvm = "work/venv-tidy/lib/python3.12/site-packages/clang_tidy/data/bin"
    for tool in ("clang-tidy", "run-clang-tidy.py"):
        write(repo, f"{llvm}/{tool}")
    sdk = subprocess.CompletedProcess([], 0, stdout="/sdk/MacOSX.sdk\n", stderr="")
    monkeypatch.setattr(tidy.subprocess, "run", lambda *a, **k: sdk)
    tc = tidy.toolchain("Darwin", repo)
    assert tc.clang_tidy == repo / llvm / "clang-tidy"
    assert tc.run_tidy == [sys.executable, str(repo / llvm / "run-clang-tidy.py")]
    assert tc.extra == ["-extra-arg=-isysroot/sdk/MacOSX.sdk"]


def test_missing_toolchain_is_an_error_on_both_platforms(repo):
    for system in ("Linux", "Darwin"):
        with pytest.raises(SystemExit) as stop:
            tidy.toolchain(system, repo)
        assert stop.value.code == 2


def test_system_toolchain_is_the_one_on_the_path(monkeypatch):
    monkeypatch.setattr(tidy.shutil, "which", lambda name: f"/usr/bin/{name}")
    tc = tidy.system_toolchain()
    assert str(tc.clang_tidy) == "/usr/bin/clang-tidy" and tc.run_tidy == ["/usr/bin/run-clang-tidy"]
    monkeypatch.setattr(tidy.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as stop:
        tidy.system_toolchain()
    assert stop.value.code == 2


def test_system_mode_leaves_out_what_the_host_database_lacks(repo, capsys):
    write(repo, "engine/a.cpp")
    write(repo, "engine/backends/hip/runtime/b.cpp")
    write_database(repo, ["engine/a.cpp"])
    kept = tidy.host_only(
        "work/build/engine", ["engine/a.cpp", "engine/backends/hip/runtime/b.cpp", "engine/backends/hip/runtime/c.h"]
    )
    assert kept == ["engine/a.cpp", "engine/backends/hip/runtime/c.h"]
    assert "1 source(s) not in work/build/engine" in capsys.readouterr().err


def test_a_new_source_the_database_does_not_list_asks_to_run_cmake_again(repo, capsys):
    write(repo, "engine/a.cpp")
    write(repo, "engine/new_test.cpp")
    write_database(repo, ["engine/a.cpp"])
    with pytest.raises(SystemExit):
        tidy.check_database("work/build/engine", ["engine/new_test.cpp"])
    assert "run cmake again" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # system mode leaves out only the GPU backends' sources, not a stale database
        tidy.host_only("work/build/engine", ["engine/a.cpp", "engine/new_test.cpp"])
    assert "run cmake again" in capsys.readouterr().err


def test_check_tidy_result_fails_closed_on_signal_kill_and_error_without_diagnostics(capsys):
    with pytest.raises(SystemExit) as sig_stop:
        tidy.check_tidy_result(-9, "partial output\n")
    assert sig_stop.value.code == 2
    assert "terminated by signal 9" in capsys.readouterr().err

    with pytest.raises(SystemExit) as err_stop:
        tidy.check_tidy_result(1, "YAML:1:1: error: unknown key 'BadCheck'\n")
    assert err_stop.value.code == 2
    assert "exited with status 1 without diagnostics" in capsys.readouterr().err

    header_finding = "Enabled checks: x\n/r/engine/other.h:10:5: warning: old [bugprone-x]\n"
    assert tidy.check_tidy_result(1, header_finding) == header_finding


def test_main_fails_closed_on_config_error_and_still_filters_unchanged_header_findings(repo, monkeypatch, capsys):
    write(repo, "engine/a.cpp", "int main() {}\n")
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])

    install_fake_llvm(repo, "Error: invalid .clang-tidy configuration", exit_code=1)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, "engine/a.cpp")
    assert stop.value.code == 2
    assert "without diagnostics" in capsys.readouterr().err

    install_fake_llvm(repo, f"{repo}/engine/unchanged.h:4:1: warning: old [misc-x]", exit_code=1)
    assert run_main(monkeypatch, "engine/a.cpp") == 0
    assert "tidy: ok (1 checked)" in capsys.readouterr().out


def test_every_database_is_checked_before_the_first_group_runs(repo, monkeypatch):
    write(repo, "engine/a.cpp")
    write(repo, "installer/b.cpp")
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])  # the installer database was never configured
    install_fake_llvm(repo)
    ran = []
    monkeypatch.setattr(tidy, "run_group", lambda *a, **k: ran.append(a) or ("", []))
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, "engine/a.cpp", "installer/b.cpp")
    assert stop.value.code == 2
    assert ran == []  # not even the engine group started


def test_a_hip_header_nothing_in_the_database_includes_asks_to_run_cmake_again(repo, monkeypatch, capsys):
    write(repo, "engine/a.cpp")
    write(repo, "engine/backends/hip/kernels/kv8.h", "#pragma once\n")
    write(repo, "engine/backends/hip/k.hip", '#include "kernels/kv8.h"\n')
    commit_all(repo)
    write_database(repo, ["engine/a.cpp"])  # configured without the HIP sources
    install_fake_llvm(repo, "Error while processing kv8.h", exit_code=1)
    with pytest.raises(SystemExit) as stop:
        run_main(monkeypatch, "engine/backends/hip/kernels/kv8.h")
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "kv8.h" in err and "Run cmake again" in err and "could not process" not in err


def test_a_hip_header_is_linted_through_its_includer_in_the_database(repo, monkeypatch, capsys):
    write(repo, "engine/backends/hip/kernels/kv8.h", "#pragma once\n")
    write(repo, "engine/backends/hip/k.hip", '#include "kernels/kv8.h"\n')
    commit_all(repo)
    write_database(repo, ["engine/backends/hip/k.hip"])
    install_fake_llvm(repo)
    assert run_main(monkeypatch, "engine/backends/hip/kernels/kv8.h") == 0


def test_shared_gpu_header_routes_to_hip_includer(repo):
    write(repo, ".clang-tidy")
    write(repo, "engine/backends/hip/.clang-tidy")
    write(repo, "engine/media/image/gpu/tower_kernels.h", "#pragma once\n")
    write(repo, "engine/backends/hip/vision/encoder_hip.hip", '#include "media/image/gpu/tower_kernels.h"\n')
    commit_all(repo)
    known = {str(repo / "engine/backends/hip/vision/encoder_hip.hip")}
    fallbacks: set[str] = set()
    sources, orphans = tidy.plan_sources(["engine/media/image/gpu/tower_kernels.h"], known, fallbacks)
    assert sources == ["engine/backends/hip/vision/encoder_hip.hip"]
    assert orphans == []
    assert fallbacks == {"engine/media/image/gpu/tower_kernels.h"}


def test_shared_gpu_header_with_own_config_includer_is_not_fallback(repo):
    write(repo, ".clang-tidy")
    write(repo, "engine/backends/hip/.clang-tidy")
    write(repo, "engine/media/image/gpu/tower_kernels.h", "#pragma once\n")
    write(repo, "engine/host.cpp", '#include "media/image/gpu/tower_kernels.h"\n')
    write(repo, "engine/backends/hip/vision/encoder_hip.hip", '#include "media/image/gpu/tower_kernels.h"\n')
    commit_all(repo)
    known = {str(repo / "engine/host.cpp"), str(repo / "engine/backends/hip/vision/encoder_hip.hip")}
    fallbacks: set[str] = set()
    sources, orphans = tidy.plan_sources(["engine/media/image/gpu/tower_kernels.h"], known, fallbacks)
    assert sources == ["engine/host.cpp"] and orphans == [] and fallbacks == set()
