# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The rules of tools/gates/cpp_safety.py that also read test files (the tests are built on every platform)."""

from cpp_safety_info import check_positional_info
from cpp_safety_msvc import check_msvc_portability
from cpp_safety_msvc_more import check_msvc_extensions
from cpp_safety_rangefor import check_range_for


def check_every_file(rel: str, source: str) -> list[str]:
    return (
        check_msvc_portability(rel, source)
        + check_msvc_extensions(rel, source)
        + check_positional_info(rel, source)
        + check_range_for(rel, source)
    )
