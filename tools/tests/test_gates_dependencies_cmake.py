# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for CMake FetchContent and ExternalProject pinning in dependencies_cmake.py."""

import dependencies
import pytest

SHA = "a" * 40
HASH = "b" * 64


@pytest.mark.parametrize(
    "snippet",
    [
        f"FetchContent_Declare(evil_url_dummy_tag\n    URL https://evil.example/a.tgz\n    GIT_TAG {SHA}\n)\n",
        (
            "ExternalProject_Add(evil_url_and_git\n"
            "    URL https://evil.example/a.tgz\n"
            "    GIT_REPOSITORY https://github.com/org/repo.git\n"
            f"    GIT_TAG {SHA}\n)\n"
        ),
        f"FetchContent_Declare(evil_tag_no_repo\n    GIT_TAG {SHA}\n)\n",
        "FetchContent_Declare(evil_unhashed_url\n    URL https://evil.example/a.tgz\n)\n",
    ],
)
def test_cmake_rejects_unhashed_url_with_dummy_git_tag(snippet):
    names, problems = dependencies.cmake_file("CMakeLists.txt", snippet)
    assert len(names) == 1
    assert len(problems) == 1


def test_cmake_accepts_hashed_url_and_pinned_git_repo():
    good = (
        f"FetchContent_Declare(good_git\n    GIT_REPOSITORY https://github.com/org/repo.git\n    GIT_TAG {SHA}\n)\n"
        f"FetchContent_Declare(good_url\n    URL https://example.org/a.tgz\n    URL_HASH SHA256={HASH}\n)\n"
    )
    assert dependencies.cmake_file("CMakeLists.txt", good) == (["good_git", "good_url"], [])


def _conditional(snippet):
    return dependencies.cmake_file("CMakeLists.txt", snippet)[1]


@pytest.mark.parametrize(
    "snippet",
    [
        "if(EXISTS ${MODEL})\n    tona_unit_test(parity SOURCES tests/a.cpp)\nendif()\n",
        'if(EXISTS "${MODEL}")\n    add_executable(test_a a.cpp)\n    add_test(NAME a COMMAND test_a)\nendif()\n',
        "if(TRUE)\n    if(EXISTS ${MODEL} AND Python3_FOUND)\n        tona_unit_test(deep)\n    endif()\nendif()\n",
        "if(NOT X)\nelseif(EXISTS ${MODEL})\n    tona_unit_test(branch)\nendif()\n",
        "if(EXISTS ${MODEL}) # note\n    TONA_UNIT_TEST(shout)\nendif()\n",
        "if(EXISTS ${A} AND EXISTS ${B})\n    tona_unit_test(both)\nelse()\n    message(STATUS skipped)\nendif()\n",
    ],
)
def test_test_target_built_only_when_a_file_exists_is_flagged(snippet):
    problems = _conditional(snippet)
    assert len(problems) == 1
    assert "SKIP_RETURN_CODE 77" in problems[0]
    assert problems[0].startswith("CMakeLists.txt:")


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "tona_unit_test(always SOURCES tests/a.cpp)\n"
            "if(EXISTS ${MODEL})\n    add_test(NAME a COMMAND test_always ${MODEL})\nendif()\n"
        ),
        "if(NOT EXISTS ${MODEL})\n    tona_unit_test(no_model)\nendif()\n",
        "if(EXISTS ${MODEL})\n    set(X 1)\nelse()\n    tona_unit_test(fallback)\nendif()\n",
        (
            "if(EXISTS ${LIB}/libggml.so)\n    add_executable(test_g g.cpp)\n"
            "    target_link_libraries(test_g PRIVATE ${LIB}/libggml.so)\nendif()\n"
        ),
        "# if(EXISTS ${MODEL})\n#     tona_unit_test(commented)\n# endif()\n",
        "if(WIN32)\n    tona_unit_test(windows_only)\nendif()\n",
    ],
)
def test_test_target_that_is_always_built_or_needs_its_linked_file_is_clean(snippet):
    assert _conditional(snippet) == []


def test_the_message_names_the_line_and_the_file():
    problems = _conditional("set(A 1)\nif(EXISTS /m.gguf)\n    tona_unit_test(x)\nendif()\n")
    assert problems == [
        "CMakeLists.txt:3: `tona_unit_test(x)` is built only when `/m.gguf` exists, "
        "so CI never compiles or lints it; build it always and skip the test with SKIP_RETURN_CODE 77"
    ]
