# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.migrate import cmake_split  # noqa: E402

OLD = """\
add_library(tona_chat server/chat.cpp)
if(HIP)
    add_library(tona_gpu gpu/a.hip)
endif()
"""
NEW = """\
add_library(tona_chat server/chat.cpp server/extra.cpp)
# images
add_library(tona_vision media/image.cpp)
target_link_libraries(tona_vision PUBLIC tona_chat)
if(HIP)
    add_library(tona_gpu gpu/a.hip)
    add_library(tona_vision_hip gpu/v.hip)
endif()
"""


def test_whole_commands_with_their_conditions():
    s = cmake_split.statements(NEW.splitlines(keepends=True))
    assert len(s) == 5
    guards, text = cmake_split.unwrap(s[4])
    assert guards == ["if(HIP)"] and text.strip() == "add_library(tona_vision_hip gpu/v.hip)"
    assert cmake_split.guarded(guards, "x()\n") == "if(HIP)\nx()\nendif()\n"


def test_added_runs_and_changed_commands():
    runs, lost = cmake_split.changes(OLD.splitlines(keepends=True), NEW.splitlines(keepends=True))
    added = [cmake_split.first_line(s) for run in runs for s in run]
    assert added == [
        "add_library(tona_vision media/image.cpp)",
        "target_link_libraries(tona_vision PUBLIC tona_chat)",
        "add_library(tona_vision_hip gpu/v.hip)",
    ]
    assert lost == ["changed: add_library(tona_chat server/chat.cpp server/extra.cpp)"]


def test_paths_as_a_module_file_names_them():
    new_paths = {"engine/server/chat.cpp", "engine/server/extra.cpp", "engine/media/image.cpp"}
    text, found = cmake_split.localize(
        "add_x(server/chat.cpp media/image.cpp)\n", "engine/server/module.cmake", new_paths
    )
    assert text == "add_x(${CMAKE_CURRENT_LIST_DIR}/chat.cpp ${PROJECT_SOURCE_DIR}/media/image.cpp)\n"
    assert found == ["server/chat.cpp", "media/image.cpp"]


def test_the_module_owning_most_paths(tmp_path):
    modules = {"engine/server/module.cmake", "engine/backends/hip/module.cmake"}
    assert cmake_split.module_of(["backends/hip/models/q/v.hip", "server/a.cpp", "backends/hip/b.hip"], modules) == (
        "engine/backends/hip/module.cmake"
    )
    assert cmake_split.module_of(["media/image.cpp"], modules) == cmake_split.MAIN


def test_main_gets_blocks_before_the_cuid_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "engine").mkdir()
    (tmp_path / cmake_split.MAIN).write_text("include(a)\nif(TARGET tona_gpu)\nendif()\n")
    cmake_split.append(cmake_split.MAIN, "add_x()\n")
    assert (tmp_path / cmake_split.MAIN).read_text() == "include(a)\nadd_x()\n\nif(TARGET tona_gpu)\nendif()\n"


def test_words_a_branch_added_to_an_existing_command():
    old = ["add_library(t", "a.cpp", "b.cpp)"]
    new = ["add_library(t", "a.cpp", "x.cpp", "b.cpp", "y.cpp)"]
    assert (
        cmake_split.edit_words("add_library(t a.cpp b.cpp)\n", old, new) == "add_library(t a.cpp x.cpp b.cpp y.cpp)\n"
    )
    assert cmake_split.edit_words("add_library(t c.cpp)\n", old, new) is None


def test_the_module_file_that_has_a_command_and_the_one_that_creates_a_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "engine/server").mkdir(parents=True)
    module = "engine/server/module.cmake"
    (tmp_path / module).write_text(
        "add_library(tona_chat server/chat.cpp)\nif(HIP)\nadd_library(tona_gpu gpu/a.hip)\nendif()\n"
    )
    old = cmake_split.statements(OLD.splitlines(keepends=True))[0]
    assert cmake_split.find_command(old, [module]) == (module, "add_library(tona_chat server/chat.cpp)\n")
    assert cmake_split.find_command(old, ["engine/missing.cmake"]) is None
    guarded = cmake_split.statements(OLD.splitlines(keepends=True))[-1]
    assert cmake_split.find_command(guarded, [module])[0] == module
    assert cmake_split.creator(("add_library", "tona_chat"), {module}) == module
    assert cmake_split.creator(("add_library", "tona_other"), {module}) is None
    assert cmake_split.creator(None, {module}) is None
