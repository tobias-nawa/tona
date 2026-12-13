# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys

import layers
import pytest
from conftest import write

TABLE = """
[layers]
base = []
gguf = ["base"]
models = ["base", "gguf", "models/*"]
"models/*" = ["base", "gguf", "models"]
"models/chat" = ["base", "models", "models/*"]
server = ["base", "models", "models/*"]
"backends/hip" = ["base", "models"]
testing = ["base"]
"""


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["layers.py", *files])
    return layers.main()


@pytest.fixture
def tree(repo):
    write(repo, "engine/layers.toml", TABLE)
    for f in (
        "base/env.h",
        "gguf/gguf.h",
        "models/arch.h",
        "models/qwen4exp/q.h",
        "models/nemotron_h/n.h",
        "models/chat/chat.h",
        "server/api.h",
        "testing/test_support.h",
        "third_party/json.hpp",
    ):
        write(repo, f"engine/{f}", "#pragma once\n")
    return repo


def check(tree, monkeypatch, path, text):
    write(tree, path, text)
    return run(monkeypatch, path)


def test_an_allowed_include_passes(tree, monkeypatch):
    assert check(tree, monkeypatch, "engine/gguf/gguf.cpp", '#include "base/env.h"\n#include "gguf/gguf.h"\n') == 0


def test_a_lower_layer_including_a_higher_one_is_reported(tree, monkeypatch, capsys):
    assert check(tree, monkeypatch, "engine/gguf/gguf.cpp", '#include "server/api.h"\n') == 1
    assert "engine/gguf/gguf.cpp:1: gguf includes server/api.h (server)" in capsys.readouterr().err


def test_one_model_module_including_another_is_reported(tree, monkeypatch, capsys):
    assert check(tree, monkeypatch, "engine/models/qwen4exp/q.cpp", '#include "models/nemotron_h/n.h"\n') == 1
    assert "models/qwen4exp includes models/nemotron_h/n.h" in capsys.readouterr().err


def test_a_named_key_wins_over_the_wildcard(tree, monkeypatch):
    assert check(tree, monkeypatch, "engine/models/chat/chat.cpp", '#include "models/nemotron_h/n.h"\n') == 0


def test_the_registry_may_name_every_model(tree, monkeypatch):
    assert check(tree, monkeypatch, "engine/models/registry.cpp", '#include "models/qwen4exp/q.h"\n') == 0


def test_relative_includes_resolve_from_the_file(tree, monkeypatch, capsys):
    assert check(tree, monkeypatch, "engine/base/x.cpp", '#include "../server/api.h"\n#include "env.h"\n') == 1
    assert "base includes ../server/api.h (server)" in capsys.readouterr().err


def test_tests_may_include_testing_others_may_not(tree, monkeypatch):
    inc = '#include "testing/test_support.h"\n'
    assert check(tree, monkeypatch, "engine/gguf/tests/test_gguf.cpp", inc) == 0
    assert check(tree, monkeypatch, "engine/gguf/gguf.cpp", inc) == 1


def test_third_party_comments_and_unknown_files_are_not_checked(tree, monkeypatch):
    text = '#include "third_party/json.hpp"\n// #include "server/api.h"\n#include "generated.h"\n#include <vector>\n'
    assert check(tree, monkeypatch, "engine/base/x.cpp", text) == 0


def test_a_file_in_no_module_is_reported(tree, monkeypatch, capsys):
    assert check(tree, monkeypatch, "engine/elsewhere/x.cpp", "int x;\n") == 1
    assert "in no module of engine/layers.toml" in capsys.readouterr().err


def test_angle_bracket_internal_include_is_checked_and_system_headers_ignored(tree, monkeypatch, capsys):
    assert check(tree, monkeypatch, "engine/gguf/gguf.cpp", "#include <vector>\n#include <base/env.h>\n") == 0
    assert check(tree, monkeypatch, "engine/gguf/gguf.cpp", "#include <server/api.h>\n") == 1
    assert "engine/gguf/gguf.cpp:1: gguf includes server/api.h (server)" in capsys.readouterr().err


def test_without_arguments_checks_tracked_files(tree, monkeypatch):
    write(tree, "engine/base/x.cpp", '#include "gguf/gguf.h"\n')
    assert run(monkeypatch) == 1


def test_relative_include_escaping_repo_root_returns_none(tree, tmp_path):
    outside = tree.parent / "outside_header.h"
    outside.write_text("#pragma once\n", encoding="utf-8")
    try:
        assert layers.resolve(tree, "engine/base/x.cpp", "../../../outside_header.h") is None
    finally:
        outside.unlink(missing_ok=True)


def test_comment_markers_inside_string_literals_do_not_hide_forbidden_include(tree, monkeypatch, capsys):
    text = 'const char* open = "/*";\n#include "server/api.h"\nconst char* close = "*/";\n'
    assert check(tree, monkeypatch, "engine/gguf/gguf.cpp", text) == 1
    assert "engine/gguf/gguf.cpp:2: gguf includes server/api.h (server)" in capsys.readouterr().err
