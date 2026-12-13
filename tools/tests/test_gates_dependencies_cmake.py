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
