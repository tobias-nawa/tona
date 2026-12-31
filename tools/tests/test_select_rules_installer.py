# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Installer sources that an engine unit test compiles itself also select that test."""

import select_rules


def test_an_installer_source_the_engine_tests_compile_selects_those_tests():
    for path in ("installer/core/setup/kv_plan.cpp", "installer/core/context_plan.cpp"):
        verdict = select_rules.outside_engine(path)
        assert verdict.installer and "setup_plan_matrix" in verdict.unit
    assert "second_chat_setup" in select_rules.outside_engine("installer/core/setup/kv_plan.cpp").unit


def test_other_installer_sources_select_only_the_installer_tests():
    verdict = select_rules.outside_engine("installer/core/hw.cpp")
    assert verdict.installer and verdict.unit == []
