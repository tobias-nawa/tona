# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys

import arch_isolation
import pytest
from conftest import write

KERNEL = "engine/backends/hip/kernels/ops/mega_op_qsa.h"


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["arch_isolation.py", *files])
    return arch_isolation.main()


def violation(repo, monkeypatch, capsys, path, text):
    write(repo, path, text)
    assert run(monkeypatch, path) == 1
    return capsys.readouterr().err


def test_kernel_header_naming_arch_id_is_reported_with_line(repo, monkeypatch, capsys):
    err = violation(repo, monkeypatch, capsys, KERNEL, "#pragma once\nconstexpr auto a = ArchId::Qwen4Exp;\n")
    assert f"{KERNEL}:2: kernel header names ArchId" in err


@pytest.mark.parametrize(
    "header", ["models/arch.h", "models/qwen35moe/qwen35moe.h", "backends/hip/models/qwen35moe/kernel_set.h"]
)
def test_kernel_header_including_an_architecture_header_is_reported(repo, monkeypatch, capsys, header):
    err = violation(
        repo, monkeypatch, capsys, "engine/backends/hip/kernels/matvec/matvec_phase.h", f'#include "{header}"\n'
    )
    assert f"kernel header includes {header}" in err


def test_kernel_header_with_shared_includes_passes(repo, monkeypatch):
    write(repo, KERNEL, '#include "backends/hip/kernels/ops/mega_op_common.h"\n#include "gguf/quant_tables.h"\n')
    assert run(monkeypatch, KERNEL) == 0


def test_comment_mentioning_the_rule_is_ignored(repo, monkeypatch):
    write(repo, KERNEL, "// never ArchId here\n/* switch (arch) { case ArchId::A: } */\nint x;\n")
    assert run(monkeypatch, KERNEL) == 0


def test_kernel_header_of_another_model_module_is_reported(repo, monkeypatch, capsys):
    err = violation(repo, monkeypatch, capsys, KERNEL, '#include "backends/hip/models/nemotron_h/mamba_dev.h"\n')
    assert "kernel header includes backends/hip/models/nemotron_h/mamba_dev.h" in err


def test_kernel_header_of_its_own_model_module_passes(repo, monkeypatch):
    own = "engine/backends/hip/models/qwen4exp/mega_op_ple.h"
    write(repo, own, '#include "backends/hip/models/qwen4exp/ple_dev.h"\n#include "models/qwen4exp/qwen4exp.h"\n')
    assert run(monkeypatch, own) == 0


@pytest.mark.parametrize(
    "head",
    ["switch (model.arch())", "switch (arch)", "switch (ArchId(x))", "switch (get_model()->arch)"],
)
def test_switch_over_arch_outside_the_mapping_files_is_reported(repo, monkeypatch, capsys, head):
    err = violation(repo, monkeypatch, capsys, "engine/server/engine.cpp", f"void f() {{\n    {head} {{}}\n}}\n")
    assert "engine/server/engine.cpp:2: switch over the architecture" in err


def test_case_arch_id_is_reported(repo, monkeypatch, capsys):
    err = violation(repo, monkeypatch, capsys, "engine/server/engine.cpp", "case ArchId::Qwen35Moe: break;\n")
    assert "case ArchId::" in err


@pytest.mark.parametrize(
    "path",
    [
        "engine/models/model_registry.cpp",
        "engine/models/arch.cpp",
        "engine/core/registry.cpp",
        "engine/backends/hip/models/qwen35moe/program_factory.cpp",
        "engine/models/ref/ref_factory.cpp",
    ],
)
def test_mapping_files_may_switch_over_the_architecture(repo, monkeypatch, path):
    write(repo, path, "switch (id) { case ArchId::Qwen4Exp: break; }\nswitch (m.arch()) {}\n")
    assert run(monkeypatch, path) == 0


def test_the_hip_runtime_is_no_mapping_file(repo, monkeypatch, capsys):
    err = violation(
        repo, monkeypatch, capsys, "engine/backends/hip/runtime/mega_build.cpp", "case ArchId::Qwen4Exp: break;\n"
    )
    assert "case ArchId::" in err


def test_switch_over_something_else_passes(repo, monkeypatch):
    write(repo, "engine/server/engine.cpp", "switch (kind) { case Kind::A: break; }\n")
    assert run(monkeypatch, "engine/server/engine.cpp") == 0


def test_files_outside_engine_are_ignored(repo, monkeypatch):
    write(repo, "tools/x.cpp", "switch (arch) {}\n")
    assert run(monkeypatch, "tools/x.cpp") == 0


def test_without_arguments_checks_tracked_files(repo, monkeypatch):
    write(repo, "engine/server/engine.cpp", "switch (arch) {}\n")
    assert run(monkeypatch) == 1


def test_without_arguments_and_no_sources_is_an_error(repo, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch)
    assert stop.value.code == 2


@pytest.mark.parametrize(
    "path",
    [
        "engine/backends/cuda/kernels/matvec.h",
        "engine/backends/cuda/kernels/ops.cuh",
        "engine/backends/cuda/models/granite_docling/kernels.h",
        "engine/backends/cuda/models/granite_docling/vision_kernels.h",
        "engine/backends/cuda/models/kolibri1/kernels_norm_moe.h",
        "engine/backends/cuda/models/kolibri1/nvfp4_dev.h",
        "engine/backends/cuda/models/qwen4exp/q4_dense_mv.h",
        "engine/backends/metal/kernels/decode.metal",
        "engine/backends/metal/kernels/models/kolibri.metal",
        "engine/backends/metal/kernels/params.h",
    ],
)
def test_cuda_and_metal_kernel_headers_are_checked(repo, monkeypatch, capsys, path):
    err = violation(repo, monkeypatch, capsys, path, "constexpr auto a = ArchId::Qwen4Exp;\n")
    assert f"{path}:1: kernel header names ArchId" in err


def test_metal_mm_switch_over_arch_is_reported(repo, monkeypatch, capsys):
    err = violation(repo, monkeypatch, capsys, "engine/backends/metal/runner.mm", "case ArchId::Qwen4Exp: break;\n")
    assert "case ArchId::" in err


def test_comment_markers_inside_string_literals_do_not_hide_arch_branch(repo, monkeypatch, capsys):
    text = 'const char* open = "/*";\ncase ArchId::Qwen4Exp: break;\nconst char* close = "*/";\n'
    err = violation(repo, monkeypatch, capsys, "engine/server/engine.cpp", text)
    assert "engine/server/engine.cpp:2: case ArchId::" in err


@pytest.mark.parametrize("header", ["inkling2_loop.h", "kolibri1.h", "ministral3.h", "granite_docling.h"])
def test_newer_model_headers_are_blocked_in_kernel_headers(repo, monkeypatch, capsys, header):
    err = violation(repo, monkeypatch, capsys, KERNEL, f'#include "{header}"\n')
    assert f"kernel header includes {header}" in err


@pytest.mark.parametrize(
    ("path", "expr"),
    [
        ("engine/server/tona_v1/routes_v1.cpp", "if (m->arch() == tona::ArchId::GraniteDocling) return;\n"),
        ("engine/apps/tona_server.cpp", "if (ArchId::Qwen4Exp != m.arch()) return;\n"),
        ("engine/core/options.h", "bool x = (a == ArchId::Kolibri1);\n"),
    ],
)
def test_arch_id_comparison_in_shared_code_is_reported(repo, monkeypatch, capsys, path, expr):
    err = violation(repo, monkeypatch, capsys, path, expr)
    assert f"{path}:1: ArchId comparison outside the mapping files" in err


def test_arch_id_comparison_in_mapping_file_and_tests_passes(repo, monkeypatch):
    write(repo, "engine/core/registry.cpp", "if (a == ArchId::Qwen4Exp) return;\n")
    write(repo, "engine/server/tests/test_x.cpp", "if (m->arch() == ArchId::GraniteDocling) return;\n")
    assert run(monkeypatch, "engine/core/registry.cpp", "engine/server/tests/test_x.cpp") == 0
